"""Vulkan versus CUDA parity and timing for the five model families of comfy-vibe-station#2332.

`dump` runs fixed requests through one `dinkster-cli` build, each case in its own daemon, and
saves every output (`.npy`) with its timing. Three kinds of case:

- Replays of captured ComfyUI FP32 runs (`--refs DIR`, one subdirectory per family holding
  `ref.safetensors` and `ref_meta.json`, as written by the Metal backend's `comfy_ref.py`):
  `<family>_4step` sends the captured start latent, conditioning and sigmas as one Euler
  `diffusion_sample` request; `<family>_first` replays only the first step (sigma 0 straight
  to 0), which returns one model evaluation.
- `qwen3_greedy`: `dinkster-cli bench-llm` greedy decode of a Qwen3 GGUF.
- Component cases on generated inputs: SD1.5 CLIP, UNet and VAE, the Wan 2.1 VAE and the
  Qwen3 GGUF encoder.

  `<family>_4step_p<k>` (k = 1..7) repeats the 4-step replay from the start latent scaled by
  `1 + 2^-9 * N(0, 1)`, a one-BF16-step perturbation with noise from `normal(shape, 2332 + k)`.

`compare` scores a candidate dump against a reference (CUDA) dump and the ComfyUI captures, as
the user ruled (issuecomment-7588907549, issuecomment-7589041753). The gate: the single model
evaluation against the ComfyUI FP32 capture at cosine >= 0.9995 for BF16 models and >= 0.995
for the FP8 Flux checkpoint, or, for a family where CUDA itself misses that bound, at least
CUDA's own cosine minus 0.0005; and the greedy tokens equal to CUDA's. Reported as
information: the single evaluation against CUDA, the mean 4-step cosine against the captured
ComfyUI FP32 latent over the captured start and its 7 perturbations next to CUDA's mean over
the same 8, and the 4-step cosine against CUDA.

    python benches/vulkan/run_parity_and_perf.py dump --cli target/release/dinkster-cli \
        --models /path/to/models --refs /path/to/refs --out /tmp/dump-cuda
    python benches/vulkan/run_parity_and_perf.py compare --ref /tmp/dump-cuda \
        --cand /tmp/dump-vulkan --refs /path/to/refs \
        --out benches/results/vulkan/parity_and_perf.json

Generated inputs come from SplitMix64 + Box-Muller in float64, so every machine feeds the same
bits regardless of NumPy version.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from dinkster_runtime.client import spawn_dinkster_daemon

# Single model evaluation against the ComfyUI FP32 capture: BF16 models, and the FP8 Flux
# checkpoint at the dense-quantized bound.
FP32_SINGLE_BOUND = {
    "sd15": 0.9995,
    "sdxl": 0.9995,
    "zimage": 0.9995,
    "flux": 0.995,
    "wan": 0.9995,
}
# Below CUDA's own cosine against the capture, for a family where CUDA misses its bound.
CUDA_LEVEL_MARGIN = 0.0005
LITERAL_COSINE = 0.9995
FAMILIES = ("sd15", "sdxl", "zimage", "flux", "wan")
PERTURBATIONS = range(1, 8)
PERTURB_SCALE = 2.0**-9

MASK64 = (1 << 64) - 1


def normal(shape: tuple[int, ...], seed: int, scale: float = 1.0) -> np.ndarray:
    """Standard normal values from SplitMix64 and Box-Muller, identical on every platform."""
    n = int(np.prod(shape))
    m = (n + 1) // 2
    with np.errstate(over="ignore"):
        idx = np.arange(1, 2 * m + 1, dtype=np.uint64)
        z = np.uint64(seed & MASK64) + idx * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    u = ((z >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
    u1, u2 = u[:m], u[m:]
    r = np.sqrt(-2.0 * np.log(u1))
    v = np.concatenate([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)])[:n]
    return (v * scale).astype(np.float32).reshape(shape)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


ST_DTYPES = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32}


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Reads a safetensors file into float32 (or integer) arrays without the safetensors package."""
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    hdr = json.loads(raw[8 : 8 + n])
    out = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        buf = raw[8 + n + a : 8 + n + b]
        if info["dtype"] == "BF16":
            bits = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << np.uint32(
                16
            )
            arr = bits.view(np.float32)
        else:
            arr = np.frombuffer(buf, dtype=ST_DTYPES[info["dtype"]])
        out[name] = arr.reshape(info["shape"]).astype(
            np.float32 if arr.dtype.kind == "f" else arr.dtype
        )
    return out


class Models:
    def __init__(self, roots: list[Path]):
        self.roots = roots
        self.used: dict[str, str] = {}

    def find(self, rel: str) -> Path:
        """`rel` is a path under a model root, or a bare file name searched in its usual folders."""
        subdirs = (
            ("",) if "/" in rel else ("checkpoints", "diffusion_models", "unet", "")
        )
        for root in self.roots:
            for sub in subdirs:
                p = root / sub / rel
                if p.exists():
                    key = f"{sub}/{rel}" if sub else rel
                    if key not in self.used:
                        self.used[key] = sha256(p)
                    return p
        raise FileNotFoundError(f"{rel} not found under {[str(r) for r in self.roots]}")


SD15 = "checkpoints/v1-5-pruned-emaonly-fp16.safetensors"
SD15_PROMPT = "A cinematic wide shot of an astronaut walking through a glowing neon forest at night."
WAN_VAE = "vae/wan_2.1_vae.safetensors"
# Written by `make-qwen3-gguf` from text_encoders/qwen_3_4b.safetensors into a lane-owned
# models root, never a shared one.
QWEN3_GGUF = "text_encoders/qwen_3_4b-Q8_0-hf.gguf"
# "The capital of France is Paris. The capital of Germany" in the Qwen3 vocabulary.
QWEN3_PROMPT = [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856]
QWEN3_NEW_TOKENS = 32


def case_sd15_clip(c, m: Models, _args) -> Any:
    return c.encode_text("clip", m.find(SD15), prompt=SD15_PROMPT)


def case_sd15_unet(c, m: Models, _args) -> Any:
    x = normal((2, 4, 64, 64), 101)
    ctx = normal((2, 77, 768), 102)
    ts = np.array([999.0, 500.0], dtype=np.float32)
    return c.forward_diffusion(
        "unet", m.find(SD15), {"x": x, "context": ctx, "timesteps": ts}
    )


def case_sd15_vae(c, m: Models, _args) -> Any:
    return c.vae_decode("vae_2d", m.find(SD15), normal((1, 4, 64, 64), 103))


def case_wan_vae(c, m: Models, _args) -> Any:
    return c.vae_decode("wan_vae", m.find(WAN_VAE), normal((1, 16, 2, 32, 32), 403))


def case_qwen3_gguf(c, m: Models, _args) -> Any:
    ids = (np.arange(48, dtype=np.int64) * 7919 + 151) % 151643
    return c.encode_text("qwen3_vl", m.find(QWEN3_GGUF), token_ids=ids.reshape(1, -1))


COMPONENT_CASES: dict[str, Callable[..., Any]] = {
    "sd15_clip": case_sd15_clip,
    "sd15_unet": case_sd15_unet,
    "sd15_vae": case_sd15_vae,
    "wan_vae": case_wan_vae,
    "qwen3_gguf": case_qwen3_gguf,
}


def replay(c, m: Models, ref_dir: Path, first_step: bool, perturb: int = 0) -> Any:
    """One Euler `diffusion_sample` request from a captured ComfyUI run (see the module doc),
    from the captured start latent or, for `perturb` > 0, its perturbation number `perturb`."""
    meta = json.loads((ref_dir / "ref_meta.json").read_text())
    ref = load_safetensors(ref_dir / "ref.safetensors")
    cfg = float(meta["cfg"])
    kw: dict[str, Any] = {"sampler": "euler", "cfg": cfg}
    if "pos_y" in ref:
        kw["pooled"] = ref["pos_y"]
    if "pos_guidance" in ref:
        kw["guidance"] = float(ref["pos_guidance"].reshape(-1)[0])
    if cfg != 1.0:
        kw["neg_context"] = ref["neg_c_crossattn"]
        if "neg_y" in ref:
            kw["neg_pooled"] = ref["neg_y"]
    sigmas = [float(s) for s in ref["sigmas"]]
    if first_step:
        sigmas = [sigmas[0], 0.0]
    ckpt = m.find(Path(meta["dk_ckpt"]).name)
    x = ref["x_init"]
    if perturb:
        noise = normal(x.shape, 2332 + perturb)
        x = (x.astype(np.float64) * (1.0 + PERTURB_SCALE * noise)).astype(np.float32)
    return c.diffusion_sample(ckpt, x, ref["pos_c_crossattn"], sigmas, **kw)


def make_qwen3_gguf(args: argparse.Namespace) -> None:
    """Q8_0 GGUF of a BF16 Qwen3 safetensors with its Hugging Face tensor names; norms and the
    embedding stay BF16."""
    import struct

    src = Path(args.src)
    with open(src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        tensors = []
        for name in sorted(k for k in hdr if k != "__metadata__"):
            info = hdr[name]
            assert info["dtype"] == "BF16", (name, info["dtype"])
            a, b = info["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            shape = info["shape"]
            if len(shape) == 2 and name.endswith("_proj.weight"):
                bits = np.frombuffer(raw, dtype=np.uint16).astype(
                    np.uint32
                ) << np.uint32(16)
                blk = bits.view(np.float32).reshape(-1, 32)
                d = (np.abs(blk).max(axis=1) / 127.0).astype(np.float16)
                df = np.maximum(d.astype(np.float32), 1e-12)[:, None]
                q = np.clip(np.round(blk / df), -127, 127).astype(np.int8)
                out = np.empty((blk.shape[0], 34), dtype=np.uint8)
                out[:, :2] = d.view(np.uint8).reshape(-1, 2)
                out[:, 2:] = q.view(np.uint8)
                tensors.append((name, 8, shape, out.tobytes()))
            else:
                tensors.append((name, 30, shape, raw))
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1))
    for blob in (b"general.architecture",):
        head += (
            struct.pack("<Q", len(blob)) + blob + struct.pack("<IQ", 8, 5) + b"qwen3"
        )
    rel, offsets = 0, []
    for name, qtype, shape, raw in tensors:
        rel += (32 - rel % 32) % 32
        offsets.append(rel)
        nb = name.encode()
        head += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(shape))
        for d in reversed(shape):
            head += struct.pack("<Q", int(d))
        head += struct.pack("<IQ", qtype, rel)
        rel += len(raw)
    head += b"\x00" * ((32 - len(head) % 32) % 32)
    with open(args.dst, "xb") as f:
        f.write(head)
        start = f.tell()
        for (_, _, _, raw), off in zip(tensors, offsets):
            f.write(b"\x00" * (start + off - f.tell()))
            f.write(raw)


def qwen3_greedy(args: argparse.Namespace, m: Models, out: Path) -> dict[str, Any]:
    """Greedy decode through `dinkster-cli bench-llm`, which takes the prompt as token ids."""
    prompt = out / "qwen3_greedy.prompt.json"
    prompt.write_text(json.dumps(QWEN3_PROMPT))
    res = out / "qwen3_greedy.bench.json"
    cmd = [
        args.cli,
        "bench-llm",
        "--budget-gib",
        str(args.budget_gib),
        "--ckpt-path",
        str(m.find(QWEN3_GGUF)),
        "--prompt-ids-json",
        str(prompt),
        "--max-new-tokens",
        str(QWEN3_NEW_TOKENS),
        "--out-json",
        str(res),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"bench-llm exited {proc.returncode}: {proc.stderr.strip()[-2000:]}"
        )
    data = json.loads(res.read_text())
    ids = np.asarray(data["generated_ids"], dtype=np.int64)
    np.save(out / "qwen3_greedy.generated_ids.npy", ids)
    keep = ("prefill_ms", "decode_tok_per_s", "generated_tokens")
    return {
        "wall_ms": wall,
        "tensors": {"generated_ids": list(ids.shape)},
        "header": {k: data[k] for k in keep if k in data},
    }


HEADER_KEYS = ("exec_ms", "total_ms", "te_ms", "unet_ms", "vae_ms", "device_ordinal")


def run_case(
    args: argparse.Namespace, models: Models, out: Path, name: str, fn
) -> dict[str, Any]:
    """Runs one case in a fresh daemon, so no stage parked by an earlier case holds budget."""
    with (
        spawn_dinkster_daemon(
            budget_gib=args.budget_gib, cli_bin=args.cli, startup_timeout_s=300
        ) as c,
        c.clone_connection(timeout=args.request_timeout_s) as rc,
    ):
        t0 = time.perf_counter()
        resp = fn(rc)
        wall = (time.perf_counter() - t0) * 1000.0
    tensors = {}
    for tname, wt in resp.tensors.items():
        arr = wt.to_numpy()
        arr = np.asarray(arr, dtype=np.float32 if arr.dtype.kind == "f" else arr.dtype)
        np.save(out / f"{name}.{tname}.npy", arr)
        tensors[tname] = list(arr.shape)
    hdr = {k: resp.header[k] for k in HEADER_KEYS if k in resp.header}
    return {"wall_ms": wall, "header": hdr, "tensors": tensors}


def all_cases(args: argparse.Namespace) -> dict[str, Callable[..., dict[str, Any]]]:
    cases: dict[str, Callable[..., dict[str, Any]]] = {}
    refs = Path(args.refs) if args.refs else None
    for fam in FAMILIES:
        if refs is None or not (refs / fam / "ref.safetensors").exists():
            continue
        for first in (True, False):
            name = f"{fam}_{'first' if first else '4step'}"
            cases[name] = lambda m, o, n=name, d=refs / fam, f=first: run_case(
                args, m, o, n, lambda c: replay(c, m, d, f)
            )
        for k in PERTURBATIONS:
            name = f"{fam}_4step_p{k}"
            cases[name] = lambda m, o, n=name, d=refs / fam, k=k: run_case(
                args, m, o, n, lambda c: replay(c, m, d, False, k)
            )
    cases["qwen3_greedy"] = lambda m, o: qwen3_greedy(args, m, o)
    for name, fn in COMPONENT_CASES.items():
        cases[name] = lambda m, o, n=name, f=fn: run_case(
            args, m, o, n, lambda c: f(c, m, args)
        )
    return cases


def dump(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir()
    models = Models([Path(p) for p in args.models])
    cases = all_cases(args)
    names = list(cases) if args.cases == "all" else args.cases.split(",")
    meta: dict[str, Any] = {
        "cli": str(Path(args.cli).resolve()),
        "host": platform.node(),
        "budget_gib": args.budget_gib,
        "cases": {},
    }
    for name in names:
        try:
            meta["cases"][name] = cases[name](models, out)
        except Exception as e:  # noqa: BLE001 - recorded so one failure hides no other case
            meta["cases"][name] = {"error": f"{type(e).__name__}: {e}"}
            print(f"{name}: ERROR {e}", flush=True)
            continue
        print(f"{name}: {meta['cases'][name]}", flush=True)
    meta["models"] = models.used
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def metrics(ref: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
    r = ref.astype(np.float64).ravel()
    c = cand.astype(np.float64).ravel()
    diff = c - r
    denom = np.linalg.norm(r) * np.linalg.norm(c)
    both_zero = not r.any() and not c.any()
    return {
        "cosine": float(r @ c / denom) if denom > 0 else (1.0 if both_zero else 0.0),
        "max_abs_diff": float(np.abs(diff).max()),
        "mean_abs_diff": float(np.abs(diff).mean()),
        "rel_l2": float(np.linalg.norm(diff) / max(np.linalg.norm(r), 1e-30)),
        "finite": bool(np.isfinite(c).all()),
    }


def load_out(d: Path, meta: dict[str, Any], name: str, tname: str) -> np.ndarray | None:
    case = meta["cases"].get(name)
    if not case or "error" in case:
        return None
    return np.load(d / f"{name}.{tname}.npy")


def compare(args: argparse.Namespace) -> None:
    ref_dir, cand_dir = Path(args.ref), Path(args.cand)
    rm = json.loads((ref_dir / "meta.json").read_text())
    cm = json.loads((cand_dir / "meta.json").read_text())
    refs = Path(args.refs)
    single, four, literal = {}, {}, {}
    ok = True
    for fam in FAMILIES:
        rdir = refs / fam
        if not (rdir / "ref.safetensors").exists():
            continue
        cap = load_safetensors(rdir / "ref.safetensors")
        x0 = cap["x_init"].astype(np.float64)
        s0 = float(cap["sigmas"][0])
        r1 = load_out(ref_dir, rm, f"{fam}_first", "latent")
        c1 = load_out(cand_dir, cm, f"{fam}_first", "latent")
        if r1 is None or c1 is None:
            single[fam] = {"error": "missing first-step output", "pass": False}
        else:
            # The model's own output (noise or velocity): (x - denoised) / sigma.
            shape = x0.shape
            mo = metrics((x0 - r1.reshape(shape)) / s0, (x0 - c1.reshape(shape)) / s0)
            cand_fp32 = metrics(
                (x0 - cap["denoised_step0"].reshape(shape)) / s0,
                (x0 - c1.reshape(shape)) / s0,
            )
            cuda_fp32 = metrics(
                (x0 - cap["denoised_step0"].reshape(shape)) / s0,
                (x0 - r1.reshape(shape)) / s0,
            )["cosine"]
            bound = FP32_SINGLE_BOUND[fam]
            meets = cand_fp32["cosine"] >= bound
            cuda_level = (
                cuda_fp32 < bound
                and cand_fp32["cosine"] >= cuda_fp32 - CUDA_LEVEL_MARGIN
            )
            single[fam] = {
                **cand_fp32,
                "bound": bound,
                "cuda_vs_comfyui_fp32": cuda_fp32,
                "pass": cand_fp32["finite"] and (meets or cuda_level),
                "pass_kind": "bound"
                if meets
                else ("cuda_level" if cuda_level else "fail"),
                "cand_vs_cuda": mo["cosine"],
            }
        r4 = load_out(ref_dir, rm, f"{fam}_4step", "latent")
        c4 = load_out(cand_dir, cm, f"{fam}_4step", "latent")
        if r4 is None or c4 is None:
            four[fam] = {"error": "missing 4-step output"}
        else:
            target = cap["final_latent_model"]
            cand = metrics(target, c4.reshape(target.shape))
            cuda = metrics(target, r4.reshape(target.shape))
            cand_all, cuda_all, missing = [cand["cosine"]], [cuda["cosine"]], []
            finite = cand["finite"]
            for k in PERTURBATIONS:
                name = f"{fam}_4step_p{k}"
                rp = load_out(ref_dir, rm, name, "latent")
                cp = load_out(cand_dir, cm, name, "latent")
                if rp is None or cp is None:
                    missing.append(name)
                    continue
                mc = metrics(target, cp.reshape(target.shape))
                finite &= mc["finite"]
                cand_all.append(mc["cosine"])
                cuda_all.append(metrics(target, rp.reshape(target.shape))["cosine"])
            cand_mean, cuda_mean = float(np.mean(cand_all)), float(np.mean(cuda_all))
            four[fam] = {
                "cand_vs_comfyui_fp32": cand,
                "cuda_vs_comfyui_fp32": cuda,
                "starts": len(cand_all),
                "cand_mean": cand_mean,
                "cand_range": [min(cand_all), max(cand_all)],
                "cuda_mean": cuda_mean,
                "cuda_range": [min(cuda_all), max(cuda_all)],
                "margin": cand_mean - cuda_mean,
                "finite": finite,
            }
            if missing:
                four[fam]["error"] = "missing perturbed 4-step outputs: " + ", ".join(
                    missing
                )
            lit = metrics(r4, c4.reshape(r4.shape))
            literal[fam] = {
                "cosine": lit["cosine"],
                "meets_0.9995": lit["cosine"] >= LITERAL_COSINE,
            }
        ok &= single[fam]["pass"]
    rg = load_out(ref_dir, rm, "qwen3_greedy", "generated_ids")
    cg = load_out(cand_dir, cm, "qwen3_greedy", "generated_ids")
    if rg is None or cg is None:
        greedy: dict[str, Any] = {"error": "missing greedy decode", "pass": False}
    else:
        n = min(len(rg), len(cg))
        first_diff = next((i for i in range(n) if rg[i] != cg[i]), None)
        greedy = {
            "reference_tokens": rg.tolist(),
            "candidate_tokens": cg.tolist(),
            "matched_prefix": n if first_diff is None else first_diff,
            "pass": len(rg) == len(cg) and first_diff is None,
        }
    ok &= greedy["pass"]
    components = {}
    for name in COMPONENT_CASES:
        rc, cc = rm["cases"].get(name), cm["cases"].get(name)
        if not rc or not cc or "error" in rc or "error" in cc:
            components[name] = {
                "error": (rc or {}).get("error") or (cc or {}).get("error") or "missing"
            }
            continue
        components[name] = {
            t: metrics(
                np.load(ref_dir / f"{name}.{t}.npy"),
                np.load(cand_dir / f"{name}.{t}.npy"),
            )
            for t in rc["tensors"]
            if np.load(ref_dir / f"{name}.{t}.npy").dtype.kind == "f"
        }
    timings = {
        name: {
            "reference_ms": rc.get("wall_ms"),
            "candidate_ms": cm["cases"].get(name, {}).get("wall_ms"),
        }
        for name, rc in rm["cases"].items()
    }
    receipt = {
        "reference": {k: rm[k] for k in ("cli", "host", "budget_gib")},
        "candidate": {k: cm[k] for k in ("cli", "host", "budget_gib")},
        "models_sha256": rm.get("models", {}),
        "models_match": rm.get("models") == cm.get("models"),
        "comfyui_captures_sha256": {
            fam: sha256(refs / fam / "ref.safetensors")
            for fam in FAMILIES
            if (refs / fam / "ref.safetensors").exists()
        },
        "ruling": [
            "https://github.com/Kosinkadink/comfy-vibe-station/issues/2332#issuecomment-7588907549",
            "https://github.com/Kosinkadink/comfy-vibe-station/issues/2332#issuecomment-7589041753",
        ],
        "perturbation": "x_init * (1 + 2^-9 * normal(shape, 2332 + k)) for k = 1..7, "
        "normal() being SplitMix64 + Box-Muller in float64, rounded to float32",
        "gate_pass": ok,
        "single_model_evaluation_vs_comfyui_fp32": {
            "cuda_level_margin": CUDA_LEVEL_MARGIN,
            **single,
        },
        "four_step_vs_comfyui_fp32_information_only": four,
        "qwen3_gguf_greedy_vs_cuda": greedy,
        "four_step_vs_cuda_information_only": {
            "literal_threshold": LITERAL_COSINE,
            **literal,
        },
        "components_vs_cuda": components,
        "wall_ms": timings,
    }
    Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {"gate_pass": ok, "single": single, "four": four, "greedy": greedy},
            indent=1,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--cli", required=True)
    d.add_argument(
        "--models", nargs="+", required=True, help="model roots searched in order"
    )
    d.add_argument(
        "--refs", help="directory of captured ComfyUI runs, one subdirectory per family"
    )
    d.add_argument("--out", required=True, help="new directory for the dump")
    d.add_argument(
        "--cases", default="all", help="comma-separated case names, or 'all'"
    )
    d.add_argument("--budget-gib", type=float, default=3.5)
    d.add_argument(
        "--request-timeout-s",
        type=float,
        default=3600.0,
        help="per-case request timeout; a CPU device such as lavapipe needs minutes",
    )
    g = sub.add_parser("make-qwen3-gguf")
    g.add_argument(
        "--src",
        required=True,
        help="BF16 Qwen3 safetensors, e.g. qwen_3_4b.safetensors",
    )
    g.add_argument(
        "--dst",
        required=True,
        help=f"new file, <extra models root>/{QWEN3_GGUF}; pass that root to dump --models",
    )
    cmp = sub.add_parser("compare")
    cmp.add_argument("--ref", required=True, help="reference (CUDA) dump")
    cmp.add_argument("--cand", required=True, help="candidate dump")
    cmp.add_argument(
        "--refs", required=True, help="captured ComfyUI runs used for both dumps"
    )
    cmp.add_argument("--out", required=True)
    args = ap.parse_args()
    {"dump": dump, "compare": compare, "make-qwen3-gguf": make_qwen3_gguf}[args.cmd](
        args
    )


if __name__ == "__main__":
    main()
