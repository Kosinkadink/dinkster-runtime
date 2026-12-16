#!/usr/bin/env python3
"""Verification and ComfyUI server benchmark for opt-in static LoRA merge modes (`Part A.3`).

Verifies every owner ruling on LoRAs (`docs/memory_system_handoff.md`):
1. Source check: zero `VmmAllocation::alloc` and zero free/budget counter reads across
   `static_lora.rs`, `adapter_hooks.rs`, `minimax_h3.rs`, and the memory-system core.
2. Storage modes under `WeightArena` streaming (`8 GiB` device memory left):
   - Default mode is `bypass` when `lora_merge_mode` is omitted.
   - `on_arrival` (ComfyUI's way): keeps unmerged host weights and LoRA factors in host memory,
     merges on GPU arrival, and reads zero bytes from disk on LoRA attach, change, and clear
     (proven by unlinking a checkpoint symlink after load and exercising attach -> swap -> clear).
   - `merged_host`: merges into `WeightArena`'s host copy and frees LoRA factors immediately,
     re-reading only affected weights from the checkpoint on LoRA change/clear, and producing
     bit-identical outputs (`max_abs_difference == 0.0`) to `on_arrival`. Its merged blocks
     are given back when host memory is asked for and merged again before the model next
     runs, with bit-identical outputs.
3. Per-LoRA selection in the real ComfyUI server:
   - Workflow chaining `LoraLoaderModelOnly` (8-step turbo LoRA, follows `lora_merge_mode`) and
     `LoraLoaderBypassModelOnly` (rank-16 LoRA, always bypasses) across `bypass` (default),
     `on_arrival`, and `merged_host` at `whole_card` and `8 GiB` left, compared against stock
     ComfyUI (`--fp32-unet` 32-bit reference and stock INT8 dynamic-VRAM merge+bypass), checking
     exact whole-card vs `8 GiB` equality (`max_abs_difference == 0.0`), exact `on_arrival` vs
     `merged_host` equality (`max_abs_difference == 0.0`), and all device memory pool invariants.
4. Real ComfyUI server step-time receipt (`client.py`, 8-step turbo LoRA, 2 prompts) at
   `whole_card` and `8 GiB` left for stock ComfyUI vs `on_arrival` and `merged_host`.
"""
from __future__ import annotations

import argparse
import asyncio
import atexit
import hashlib
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from client import GIB, routed, tolerance_ms, verdict  # noqa: E402
from fidelity import ancestors, run_prompt, run_side, saved_tensors, serving  # noqa: E402


def compare(a, b) -> dict[str, float]:
    import torch

    af = a.double().flatten()
    bf = b.double().flatten()
    cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())
    denom = float(bf.pow(2).mean().sqrt().item()) or 1.0
    rel = float((af - bf).pow(2).mean().sqrt().item()) / denom
    return {"cosine_similarity": cos, "relative_rms_error": rel}


def same_values(a, b) -> dict[str, object]:
    af = a.double().flatten()
    bf = b.double().flatten()
    diff = float((af - bf).abs().max().item())
    denom = float(bf.pow(2).mean().sqrt().item()) or 1.0
    rel = float((af - bf).pow(2).mean().sqrt().item()) / denom
    return {"equal": diff == 0.0, "max_abs_difference": diff, "relative_rms_error": rel}


from memory_system_test import (  # noqa: E402
    HELD,
    SOURCE_COUNTS,
    SYSTEM_SOURCES,
    raw_counter_reads,
)


def git_head(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def lora_source_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for src in (
        REPO / "crates" / "dinkster-nn" / "src" / "static_lora.rs",
        REPO / "crates" / "dinkster-nn" / "src" / "adapter_hooks.rs",
        REPO / "crates" / "dinkster-models" / "src" / "minimax_h3.rs",
    ):
        text = src.read_text()
        rel = src.relative_to(REPO).as_posix()
        for name, pattern in SOURCE_COUNTS.items():
            counts[f"{rel}: {name}"] = len(pattern.findall(text))
    reads = [r for path in SYSTEM_SOURCES for r in raw_counter_reads(path)]
    key = "budget, allocated or free counters read on the arena's path" + (
        ": " + ", ".join(sorted(set(reads))) if reads else ""
    )
    counts[key] = len(reads)
    return counts


def lora_pairs_of_file(lora_path: str) -> list[dict]:
    """Every low-rank pair of a safetensors LoRA as the byte ranges of its two factors, read
    from the file's header."""
    with open(lora_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_start = 8 + header_len
        pairs = []
        for name, down in header.items():
            if not name.endswith(".lora_down.weight"):
                continue
            module = name[: -len(".lora_down.weight")]
            up = header[module + ".lora_up.weight"]
            pair = {
                "module": module,
                "file": lora_path,
                "a_offset": data_start + down["data_offsets"][0],
                "a_len": down["data_offsets"][1] - down["data_offsets"][0],
                "a_dtype": down["dtype"],
                "a_shape": down["shape"],
                "b_offset": data_start + up["data_offsets"][0],
                "b_len": up["data_offsets"][1] - up["data_offsets"][0],
                "b_dtype": up["dtype"],
                "b_shape": up["shape"],
            }
            alpha = header.get(module + ".alpha")
            if alpha is not None:
                f.seek(data_start + alpha["data_offsets"][0])
                fmt = {"F32": "<f", "F16": "<e", "F64": "<d"}[alpha["dtype"]]
                pair["alpha"] = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            pairs.append(pair)
    return pairs


def worker_storage_modes(ckpt: str, lora_path: str, ffi_lib: str, out_json: str) -> None:
    os.environ["DINKSTER_FFI_LIB"] = ffi_lib
    sys.path[:0] = [str(REPO / "python")]
    import torch
    from dinkster_runtime.patcher import DinksterBackend, DinksterH3Engine

    tmp_dir = Path(tempfile.mkdtemp(prefix="dk_lora_symlink_"))
    # Holds two copies of the LoRA file; removed when this worker process ends, pass or fail.
    atexit.register(shutil.rmtree, tmp_dir, ignore_errors=True)
    ckpt_link = tmp_dir / "ckpt_link.safetensors"
    os.symlink(Path(ckpt).resolve(), ckpt_link)

    dev = torch.device("cuda:0")
    total_bytes = torch.cuda.mem_get_info(dev)[1]
    backend = DinksterBackend(budget_gib=total_bytes / GIB)
    engine = DinksterH3Engine(
        backend=backend,
        checkpoint_path=ckpt_link,
        init_cap_s_len=1024,
        init_max_embed_rows=1024,
        init_max_t_slots=4,
        attn_meta={"dense": "flash", "use_sol": False},
    )

    gen = torch.Generator().manual_seed(42)
    vid_t, lat_h, lat_w, aud_t, text_len = 2, 16, 16, 8, 32
    v_in = torch.randn((1, 24, vid_t, lat_h, lat_w), generator=gen, dtype=torch.float32).to(dev)
    a_in = torch.randn((1, 32, 2, aud_t), generator=gen, dtype=torch.float32).to(dev)
    txt_bf16 = torch.randn((1, text_len, 5376), generator=gen, dtype=torch.bfloat16).to(dev)
    attn_meta = {"dense": "flash", "use_sol": False}

    def eval_once():
        v_out, a_out = engine.forward_velocity(
            v_in,
            a_in,
            txt_bf16,
            0.75,
            0,
            {},
            None,
            None,
            attn_meta,
        )
        return torch.cat([v_out.flatten().float().cpu(), a_out.flatten().float().cpu()])

    # 1. Baseline unmerged run (triggers lazy load from ckpt_link while link exists).
    base_out = eval_once()
    num_resident = engine.num_resident_blocks

    # Unlink checkpoint symlink to prove `on_arrival` reads zero bytes from disk on attach/swap/clear!
    os.unlink(ckpt_link)
    on_arrival_no_disk_ok = False
    try:
        matched_oa_1 = engine.set_static_lora_merge(
            "on_arrival", [{"path": lora_path, "strength_model": 1.0, "force_bypass": False}]
        )
        oa_1_out = eval_once()
        matched_oa_half = engine.set_static_lora_merge(
            "on_arrival", [{"path": lora_path, "strength_model": 0.5, "force_bypass": False}]
        )
        oa_half_out = eval_once()
        engine.clear_static_lora_merge()
        oa_cleared_out = eval_once()
        on_arrival_no_disk_ok = True
    finally:
        pass

    # Verify `merged_host` DOES attempt to read checkpoint when symlink is absent.
    merged_host_requires_ckpt_on_change = False
    try:
        engine.set_static_lora_merge(
            "merged_host", [{"path": lora_path, "strength_model": 1.0, "force_bypass": False}]
        )
    except RuntimeError:
        merged_host_requires_ckpt_on_change = True

    # Restore symlink and test `merged_host` attach -> swap -> clear parity against `on_arrival`.
    os.symlink(Path(ckpt).resolve(), ckpt_link)
    matched_mh_1 = engine.set_static_lora_merge(
        "merged_host", [{"path": lora_path, "strength_model": 1.0, "force_bypass": False}]
    )
    mh_1_out = eval_once()
    matched_mh_half = engine.set_static_lora_merge(
        "merged_host", [{"path": lora_path, "strength_model": 0.5, "force_bypass": False}]
    )
    mh_half_out = eval_once()

    # Merged blocks are given back like any others when host memory is asked for, and are
    # read from the checkpoint and merged again before the model next runs.
    engine.park_to_host()
    held_parked = backend.host_ram_pool_stats()["held_host_bytes"]
    given_back = backend.release_host_ram(held_parked)
    held_given_back = backend.host_ram_pool_stats()["held_host_bytes"]
    mh_half_again_out = eval_once()

    # A LoRA file that changed since it was merged is not merged again into blocks given
    # back, which would no longer match the blocks that kept the merge. Setting the merge
    # anew then writes every merged block.
    lora_copy = tmp_dir / "lora_copy.safetensors"
    shutil.copyfile(lora_path, lora_copy)
    engine.set_static_lora_merge(
        "merged_host", [{"path": str(lora_copy), "strength_model": 0.5, "force_bypass": False}]
    )
    engine.park_to_host()
    backend.release_host_ram(backend.host_ram_pool_stats()["held_host_bytes"])
    os.utime(lora_copy, ns=(1_000_000_000, 1_000_000_000))
    changed_lora_refused = False
    try:
        eval_once()
    except RuntimeError:
        changed_lora_refused = True
    engine.set_static_lora_merge(
        "merged_host", [{"path": lora_path, "strength_model": 0.5, "force_bypass": False}]
    )
    mh_half_set_anew_out = eval_once()

    def give_all_host_copies_back() -> dict[str, int]:
        engine.park_to_host()
        held = backend.host_ram_pool_stats()["held_host_bytes"]
        backend.release_host_ram(held)
        return {
            "held_host_bytes_parked": held,
            "held_host_bytes_after": backend.host_ram_pool_stats()["held_host_bytes"],
        }

    # The same LoRA with its pairs named by the caller, as an application passes them that
    # matched the LoRA to the model itself. Given as byte ranges of the LoRA file, the merge
    # is the one made from the path, and merged blocks are given back and merged again.
    file_pairs = lora_pairs_of_file(lora_path)
    matched_file_pairs = engine.set_static_lora_merge(
        "merged_host", [{"pairs": file_pairs, "strength_model": 0.5, "force_bypass": False}]
    )
    file_pairs_out = eval_once()
    file_pairs_given_back = give_all_host_copies_back()
    file_pairs_again_out = eval_once()

    # A LoRA an application holds in tensors with no file behind them is written to a file
    # by the wrapper, so it is merged, given back and merged again like any other.
    import torch
    from dinkster_runtime.patcher import _build_lora_source

    torch_dtypes = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
    lora_bytes = bytearray(Path(lora_path).read_bytes())

    def held_tensor(offset: int, length: int, dtype: str, shape: list[int]):
        dt = torch_dtypes[dtype]
        count = length // torch.empty((), dtype=dt).element_size()
        return torch.frombuffer(lora_bytes, dtype=dt, count=count, offset=offset).reshape(shape).clone()

    held_source = _build_lora_source(
        "held_in_tensors",
        [
            (
                pair["module"],
                held_tensor(pair["b_offset"], pair["b_len"], pair["b_dtype"], pair["b_shape"]),
                held_tensor(pair["a_offset"], pair["a_len"], pair["a_dtype"], pair["a_shape"]),
                pair.get("alpha"),
            )
            for pair in file_pairs
        ],
    )
    held_files = {pair["file"] for pair in held_source.spec["pairs"]}
    matched_held_pairs = engine.set_static_lora_merge(
        "merged_host", [{**held_source.spec, "strength_model": 0.5, "force_bypass": False}]
    )
    held_pairs_out = eval_once()
    held_pairs_given_back = give_all_host_copies_back()
    held_pairs_again_out = eval_once()

    # The runtime takes no LoRA that does not name the file it comes from.
    pair_without_file = {k: v for k, v in file_pairs[0].items() if k != "file"}
    pair_without_file_refused = False
    try:
        engine.set_static_lora_merge(
            "merged_host", [{"pairs": [pair_without_file], "strength_model": 0.5, "force_bypass": False}]
        )
    except RuntimeError:
        pair_without_file_refused = True

    # Merged on arrival, the LoRA's factors are kept on the host for the next upload to the
    # device. They are counted with the weights and given back with them when host memory is
    # asked for. Once the device's copy is gone as well, the next run reads them from the
    # LoRA file again, and refuses a file that changed since they were first read.
    oa_lora_copy = tmp_dir / "lora_copy_on_arrival.safetensors"
    shutil.copyfile(lora_path, oa_lora_copy)
    engine.set_static_lora_merge(
        "on_arrival", [{"path": str(oa_lora_copy), "strength_model": 0.5, "force_bypass": False}]
    )
    oa_factors_out = eval_once()
    # A model that left the device and comes back from its host copies is merged again.
    engine.park_to_host()
    oa_after_park_out = eval_once()
    oa_factors_given_back = give_all_host_copies_back()
    backend.reclaim_vram(total_bytes)
    oa_reloads_before = backend.host_ram_pool_stats()["tier2_reloaded_bytes"]
    oa_factors_again_out = eval_once()
    oa_reloaded_bytes = backend.host_ram_pool_stats()["tier2_reloaded_bytes"] - oa_reloads_before
    give_all_host_copies_back()
    backend.reclaim_vram(total_bytes)
    os.utime(oa_lora_copy, ns=(1_000_000_000, 1_000_000_000))
    oa_changed_lora_refused = False
    try:
        eval_once()
    except RuntimeError:
        oa_changed_lora_refused = True
    engine.set_static_lora_merge(
        "on_arrival", [{"path": lora_path, "strength_model": 0.5, "force_bypass": False}]
    )
    oa_set_anew_out = eval_once()

    engine.clear_static_lora_merge()
    mh_cleared_out = eval_once()

    pool = backend.pool_stats()
    engine.close()

    Path(out_json).write_text(
        json.dumps(
            {
                "num_resident_blocks_at_8gib": num_resident,
                "on_arrival_zero_disk_reads_with_unlinked_checkpoint": on_arrival_no_disk_ok,
                "merged_host_re_reads_checkpoint": merged_host_requires_ckpt_on_change,
                "matched_sites": {
                    "on_arrival_1.0": matched_oa_1,
                    "on_arrival_0.5": matched_oa_half,
                    "merged_host_1.0": matched_mh_1,
                    "merged_host_0.5": matched_mh_half,
                },
                "lora_effect_max_diff_from_unmerged": float((oa_1_out - base_out).abs().max().item()),
                "on_arrival_clear_vs_base_max_abs_diff": float((oa_cleared_out - base_out).abs().max().item()),
                "merged_host_1.0_vs_on_arrival_1.0_max_abs_diff": float((mh_1_out - oa_1_out).abs().max().item()),
                "merged_host_0.5_vs_on_arrival_0.5_max_abs_diff": float((mh_half_out - oa_half_out).abs().max().item()),
                "merged_host_given_back": {
                    "held_host_bytes_parked": held_parked,
                    "given_back_bytes": given_back,
                    "held_host_bytes_after": held_given_back,
                },
                "merged_host_0.5_after_given_back_vs_before_max_abs_diff": float(
                    (mh_half_again_out - mh_half_out).abs().max().item()
                ),
                "merged_host_changed_lora_file_refused": changed_lora_refused,
                "merged_host_0.5_set_anew_vs_before_max_abs_diff": float(
                    (mh_half_set_anew_out - mh_half_out).abs().max().item()
                ),
                "merged_host_file_pairs": {
                    "matched_sites": matched_file_pairs,
                    "vs_path_max_abs_diff": float((file_pairs_out - mh_half_out).abs().max().item()),
                    "given_back": file_pairs_given_back,
                    "after_given_back_vs_before_max_abs_diff": float(
                        (file_pairs_again_out - file_pairs_out).abs().max().item()
                    ),
                },
                "merged_host_pairs_held_in_tensors": {
                    "matched_sites": matched_held_pairs,
                    "written_to_one_file_of_its_own": len(held_files) == 1 and lora_path not in held_files,
                    "vs_path_max_abs_diff": float((held_pairs_out - mh_half_out).abs().max().item()),
                    "given_back": held_pairs_given_back,
                    "after_given_back_vs_before_max_abs_diff": float(
                        (held_pairs_again_out - held_pairs_out).abs().max().item()
                    ),
                },
                "pair_without_file_refused": pair_without_file_refused,
                "on_arrival_factors": {
                    "lora_file_bytes": os.path.getsize(lora_path),
                    "vs_first_on_arrival_max_abs_diff": float((oa_factors_out - oa_half_out).abs().max().item()),
                    "given_back": oa_factors_given_back,
                    "after_given_back_vs_before_max_abs_diff": float(
                        (oa_factors_again_out - oa_factors_out).abs().max().item()
                    ),
                    "after_park_vs_before_max_abs_diff": float((oa_after_park_out - oa_factors_out).abs().max().item()),
                    "host_bytes_read_again_with_device_copy_gone": oa_reloaded_bytes,
                    "changed_lora_file_refused": oa_changed_lora_refused,
                    "set_anew_vs_before_max_abs_diff": float((oa_set_anew_out - oa_factors_out).abs().max().item()),
                },
                "merged_host_clear_vs_base_max_abs_diff": float((mh_cleared_out - base_out).abs().max().item()),
                "end_pool": pool,
            },
            indent=1,
        )
        + "\n"
    )


def mixed_lora_prompt(
    spec: dict,
    side: str,
    static_lora: tuple[str, float],
    bypass_lora: tuple[str, float] | None,
    lora_merge_mode: str = "bypass",
) -> dict:
    prompt = routed(spec) if side == "runtime" else json.loads(json.dumps(spec["prompt"]))
    if side == "runtime":
        prompt["dinkster_route"]["inputs"]["lora_merge_mode"] = lora_merge_mode
    model = "dinkster_route" if side == "runtime" else spec["model_loader"]

    last_lora_node = "mixed_static_lora"
    prompt["mixed_static_lora"] = {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": [model, 0], "lora_name": static_lora[0], "strength_model": static_lora[1]},
    }
    if bypass_lora is not None:
        prompt["mixed_bypass_lora"] = {
            "class_type": "LoraLoaderBypassModelOnly",
            "inputs": {
                "model": ["mixed_static_lora", 0],
                "lora_name": bypass_lora[0],
                "strength_model": bypass_lora[1],
            },
        }
        last_lora_node = "mixed_bypass_lora"

    for nid, node in prompt.items():
        if nid in ("mixed_static_lora", "mixed_bypass_lora"):
            continue
        for name, value in node["inputs"].items():
            if isinstance(value, list) and value[:2] == [model, 0]:
                node["inputs"][name] = [last_lora_node, 0]

    keep = ancestors(prompt, spec["sampler_node"])
    prompt = {k: v for k, v in prompt.items() if k in keep}
    prompt["fidelity_save"] = {
        "class_type": "DinksterSaveLatentTensors",
        "inputs": {"samples": [spec["sampler_node"], 0], "filename": "fidelity.safetensors"},
    }
    return prompt


async def run_mixed_server_fidelity(args, paths_yaml: Path, log_dir: Path) -> dict:
    workflow = HERE / "workflows" / "minimax_h3.json"
    spec = json.loads(workflow.read_text())
    spec["prompt"]["sigmas"]["inputs"]["steps"] = 1
    spec["prompt"]["unet"]["inputs"]["unet_name"] = "minimax_h3_fl2va_int8_convrot.safetensors"

    ref_spec = json.loads(json.dumps(spec))
    ref_spec["prompt"]["unet"]["inputs"]["unet_name"] = "minimax_h3_fl2va_bf16.safetensors"

    static_lora = (Path(args.turbo_lora).name, 1.0)
    bypass_lora = (Path(args.secondary_lora).name, 1.0)

    class SideArgs:
        comfy_dir = args.comfy_dir
        ffi_lib = args.ffi_lib
        runtime_python = str(REPO / "python")
        python = args.python
        port = args.port + 50
        reference_server_args = "--fp32-unet"
        pool_stats = True

    sargs = SideArgs()
    # 1. Ground-truth 32-bit reference (`--fp32-unet` on BF16 checkpoint, both LoRAs applied at full precision)
    ref_prompt = mixed_lora_prompt(ref_spec, "reference", static_lora, bypass_lora)
    ref_tensors, _ = await run_side(sargs, ref_prompt, paths_yaml, log_dir / "mixed_ref_fp32.log", "reference")

    # 2. Stock ComfyUI on INT8 checkpoint (Node 1 merged on arrival via LowVramPatch, Node 2 bypassed)
    comfy_prompt = mixed_lora_prompt(spec, "comfy", static_lora, bypass_lora)
    comfy_tensors, _ = await run_side(sargs, comfy_prompt, paths_yaml, log_dir / "mixed_comfy_int8.log", "comfy")

    # 3. Runtime modes (`bypass` default, `on_arrival`, `merged_host`) at `whole_card` and `8 GiB` left
    modes_out: dict[str, dict] = {
        "comfy_int8_vs_fp32_ref": [compare(comfy_tensors[i], ref_tensors[i]) for i in range(len(ref_tensors))],
    }
    mode_tensors: dict[str, list] = {}
    pools: dict[str, dict] = {}
    for mode in ("bypass", "on_arrival", "merged_host"):
        for left in (None, 8.0):
            tag = f"{mode}_whole_card" if left is None else f"{mode}_8gib_left"
            rt_prompt = mixed_lora_prompt(spec, "runtime", static_lora, bypass_lora, lora_merge_mode=mode)
            if mode == "bypass":
                # Omit explicit widget value on default test to verify default is `bypass`!
                del rt_prompt["dinkster_route"]["inputs"]["lora_merge_mode"]
            tensors, pool = await run_side(
                sargs, rt_prompt, paths_yaml, log_dir / f"mixed_{tag}.log", "runtime", left_gib=left
            )
            mode_tensors[tag] = tensors
            pools[tag] = pool
            modes_out[f"{tag}_vs_fp32_ref"] = [compare(tensors[i], ref_tensors[i]) for i in range(len(ref_tensors))]
            modes_out[f"{tag}_vs_comfy_int8"] = [
                compare(tensors[i], comfy_tensors[i]) for i in range(len(comfy_tensors))
            ]

    equality = {
        "bypass_8gib_vs_whole_card": [
            same_values(mode_tensors["bypass_8gib_left"][i], mode_tensors["bypass_whole_card"][i])
            for i in range(len(ref_tensors))
        ],
        "on_arrival_8gib_vs_whole_card": [
            same_values(mode_tensors["on_arrival_8gib_left"][i], mode_tensors["on_arrival_whole_card"][i])
            for i in range(len(ref_tensors))
        ],
        "merged_host_8gib_vs_whole_card": [
            same_values(mode_tensors["merged_host_8gib_left"][i], mode_tensors["merged_host_whole_card"][i])
            for i in range(len(ref_tensors))
        ],
        "merged_host_vs_on_arrival_whole_card": [
            same_values(mode_tensors["merged_host_whole_card"][i], mode_tensors["on_arrival_whole_card"][i])
            for i in range(len(ref_tensors))
        ],
        "merged_host_vs_on_arrival_8gib": [
            same_values(mode_tensors["merged_host_8gib_left"][i], mode_tensors["on_arrival_8gib_left"][i])
            for i in range(len(ref_tensors))
        ],
    }
    return {"comparisons": modes_out, "equality": equality, "pools": pools}


async def run_stock_loader_gives_host_memory_back(args, paths_yaml: Path, log_dir: Path) -> dict:
    """Runs a workflow whose LoRA comes from ComfyUI's own `LoraLoaderModelOnly` with the
    runtime in `merged_host` mode, has the server unload its models and give back all host
    memory the runtime's weights hold, and runs the workflow again. ComfyUI hands such a
    LoRA over as tensors, which the runtime reads from the LoRA file they were loaded from,
    so the merged weights can be given back and are merged again for the second run."""
    spec = json.loads((HERE / "workflows" / "minimax_h3.json").read_text())
    spec["prompt"]["sigmas"]["inputs"]["steps"] = 1
    spec["prompt"]["unet"]["inputs"]["unet_name"] = "minimax_h3_fl2va_int8_convrot.safetensors"
    prompt = mixed_lora_prompt(
        spec, "runtime", (Path(args.secondary_lora).name, 1.0), None, lora_merge_mode="merged_host"
    )

    class SideArgs:
        comfy_dir = args.comfy_dir
        ffi_lib = args.ffi_lib
        runtime_python = str(REPO / "python")
        python = args.python
        port = args.port + 50

    log_path = log_dir / "stock_loader_merged_host_given_back.log"
    async with serving(SideArgs(), paths_yaml, log_path, "runtime") as (session, base, out_dir):
        await run_prompt(session, base, prompt)
        first = saved_tensors(out_dir)
        async with session.post(f"{base}/dinkster_runtime/give_host_memory_back") as resp:
            given_back = await resp.json()
        # ComfyUI runs the sampler again only for changed inputs. This strength differs from
        # the first as a 64-bit number, which is what ComfyUI compares, and is the same 32-bit
        # number, which is what the LoRA is merged with.
        again = json.loads(json.dumps(prompt))
        again["mixed_static_lora"]["inputs"]["strength_model"] = 1.0 + 1e-10
        await run_prompt(session, base, again)
        second = saved_tensors(out_dir)
    return {
        "given_back": given_back,
        "second_run_vs_first": [same_values(first[i], second[i]) for i in range(len(first))],
        "merged_as_weights_arrive_instead": "merged on arrival and not into the host copies" in log_path.read_text(),
    }


async def run_on_arrival_after_model_left_device(args, paths_yaml: Path, log_dir: Path) -> dict:
    """Runs a workflow with a LoRA merged on arrival with one text and then with another,
    with `--on-arrival-return-left-gib` of device memory left: too little for the diffusion
    model beside the text encoder, so the diffusion model gives the device up whole while
    the second text is encoded and then comes back. A fresh server then runs the second
    text alone, where the model's weights are placed once. Both outputs for the second text
    must be equal: the LoRA is merged into the weights that come back as it is into the
    weights first placed. The server's log must say that the engine gave the device up,
    so a memory level at which it does not cannot pass the check."""
    spec = json.loads((HERE / "workflows" / "minimax_h3.json").read_text())
    spec["prompt"]["sigmas"]["inputs"]["steps"] = 1
    spec["prompt"]["unet"]["inputs"]["unet_name"] = "minimax_h3_fl2va_int8_convrot.safetensors"
    prompt = mixed_lora_prompt(
        spec, "runtime", (Path(args.secondary_lora).name, 1.0), None, lora_merge_mode="on_arrival"
    )
    text_inputs = [
        (nid, name)
        for nid, node in prompt.items()
        for name, value in node["inputs"].items()
        if name == "prompt" and isinstance(value, str)
    ]
    if not text_inputs:
        raise RuntimeError("the workflow has no text input named prompt")
    other = json.loads(json.dumps(prompt))
    for nid, name in text_inputs:
        other[nid]["inputs"][name] = "A red fox walks through fresh snow at dawn."

    class SideArgs:
        comfy_dir = args.comfy_dir
        ffi_lib = args.ffi_lib
        runtime_python = str(REPO / "python")
        python = args.python
        port = args.port + 50

    left_gib = args.on_arrival_return_left_gib
    log_path = log_dir / "on_arrival_after_model_left_device.log"
    async with serving(SideArgs(), paths_yaml, log_path, "runtime", left_gib) as (session, base, out_dir):
        await run_prompt(session, base, prompt)
        first = saved_tensors(out_dir)
        await run_prompt(session, base, other)
        after_return = saved_tensors(out_dir)
    gave_device_up = "engine parked for ComfyUI" in log_path.read_text(errors="replace")
    fresh_log_path = log_dir / "on_arrival_placed_once.log"
    async with serving(SideArgs(), paths_yaml, fresh_log_path, "runtime", left_gib) as (session, base, out_dir):
        await run_prompt(session, base, other)
        placed_once = saved_tensors(out_dir)
    return {
        "device_memory_left_gib": left_gib,
        "engine_gave_device_up": gave_device_up,
        "other_text_vs_first": [same_values(first[i], after_return[i]) for i in range(len(first))],
        "after_return_vs_placed_once": [
            same_values(placed_once[i], after_return[i]) for i in range(len(placed_once))
        ],
    }


def on_arrival_after_model_left_device_failures(result: dict) -> list[str]:
    failures = []
    if not result["engine_gave_device_up"]:
        failures.append(
            "on_arrival after the model left the device: the engine did not give the device up "
            f"with {result['device_memory_left_gib']} GiB left, so nothing was checked"
        )
    if all(eq["equal"] for eq in result["other_text_vs_first"]):
        failures.append("on_arrival after the model left the device: another text gave the first text's output")
    for idx, eq in enumerate(result["after_return_vs_placed_once"]):
        if not eq["equal"]:
            failures.append(
                f"on_arrival after the model left the device: tensor {idx} differs from the same "
                f"workflow on a server that placed the model once: {eq}"
            )
    return failures


def make_turbo_lora_workflow(base_workflow: Path, lora_name: str, dst: Path) -> Path:
    spec = json.loads(base_workflow.read_text())
    prompt = spec["prompt"]
    model_id = spec["model_loader"]
    prompt["turbo_lora"] = {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": [model_id, 0], "lora_name": lora_name, "strength_model": 1.0},
    }
    for nid, node in prompt.items():
        if nid == "turbo_lora":
            continue
        for k, v in node["inputs"].items():
            if isinstance(v, list) and v[:2] == [model_id, 0]:
                node["inputs"][k] = ["turbo_lora", 0]
    # Keep stock 20 steps from `workflows/minimax_h3.json` (matching `minimax_h3_lora_cost/`)
    # so `client.py`'s `mid_sampler` (step 10) and `late_sampler` (step 15) sample steady-state
    # passes after `WeightArena`'s step-7 lookahead auto-tune.
    spec["checkpoints"].setdefault("loras", lora_name)
    dst.write_text(json.dumps(spec, indent=1) + "\n")
    return dst


def write_model_paths_yaml(args) -> tuple[Path, Path, Path]:
    """Writes the extra model paths file the servers of this test start with, which names
    the models directory and the directories of both LoRAs. Returns the temporary directory
    it is in, its path and the models directory."""
    tmp_cfg = Path(tempfile.mkdtemp(prefix="dk_lora_paths_"))
    atexit.register(shutil.rmtree, tmp_cfg, ignore_errors=True)
    lora_dirs = sorted(
        {
            str(Path(args.models_dir).resolve() / "loras"),
            str(Path(args.turbo_lora).resolve().parent),
            str(Path(args.secondary_lora).resolve().parent),
        }
    )
    paths_yaml = tmp_cfg / "extra_model_paths.yaml"
    models_root = Path(args.models_dir).resolve()
    paths_yaml.write_text(
        "dinkster_bench:\n"
        f"  base_path: {models_root}\n"
        "  diffusion_models: diffusion_models\n"
        "  checkpoints: checkpoints\n"
        "  text_encoders: text_encoders\n"
        "  vae: vae\n"
        "  loras: |\n"
        + "".join(f"    {d}\n" for d in lora_dirs)
        + f"dinkster_custom:\n  custom_nodes: {HERE / 'custom_nodes'}\n"
    )
    return tmp_cfg, paths_yaml, models_root


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comfy-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--ffi-lib", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--turbo-lora",
        default="/mnt/data3/models/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    )
    ap.add_argument(
        "--secondary-lora",
        default="/mnt/data2/agent-lanes/cuda-backend-neutral-20261210/scratch/loras/h3_random_rank16.safetensors",
    )
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--port", type=int, default=8580)
    ap.add_argument(
        "--on-arrival-return-left-gib",
        type=float,
        default=8.0,
        help="device memory left for the check of a LoRA merged on arrival after the model left the device",
    )
    ap.add_argument("--worker-storage-modes", action="store_true")
    ap.add_argument(
        "--only-on-arrival-after-model-left-device",
        action="store_true",
        help="run that server check alone and print its result",
    )
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--worker-out", default="")
    args = ap.parse_args()

    if args.worker_storage_modes:
        worker_storage_modes(args.ckpt, args.secondary_lora, args.ffi_lib, args.worker_out)
        return

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "minimax_h3_lora_merge_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    if args.only_on_arrival_after_model_left_device:
        _, paths_yaml, _ = write_model_paths_yaml(args)
        result = asyncio.run(run_on_arrival_after_model_left_device(args, paths_yaml, log_dir))
        print(json.dumps(result, indent=1))
        failures = on_arrival_after_model_left_device_failures(result)
        for failure in failures:
            print(failure)
        sys.exit(1 if failures else 0)

    counts = lora_source_counts()
    for name, n in counts.items():
        if n:
            failures.append(f"source contains {n} of: {name}")

    # 1. Storage-modes unit/streaming test at 8 GiB left with unlinked checkpoint symlink
    ckpt = Path(args.models_dir) / "diffusion_models" / "minimax_h3_fl2va_int8_convrot.safetensors"
    storage_json = out_dir / "minimax_h3_lora_storage_modes_8gib.json"
    ballast = subprocess.Popen(
        [args.python, str(HERE / "ballast.py"), str(int(8.0 * GIB))],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    if not ballast.stdout.readline().startswith("ready"):
        raise RuntimeError("ballast failed to start")
    try:
        cmd_storage = [
            args.python,
            str(Path(__file__).resolve()),
            "--comfy-dir",
            args.comfy_dir,
            "--models-dir",
            args.models_dir,
            "--ffi-lib",
            args.ffi_lib,
            "--out-dir",
            str(out_dir),
            "--secondary-lora",
            args.secondary_lora,
            "--worker-storage-modes",
            "--ckpt",
            str(ckpt),
            "--worker-out",
            str(storage_json),
        ]
        print("+", shlex.join(cmd_storage), flush=True)
        subprocess.run(cmd_storage, check=True)
    finally:
        ballast.stdin.close()
        ballast.wait(timeout=15)

    storage = json.loads(storage_json.read_text())
    if storage["num_resident_blocks_at_8gib"] >= 48:
        failures.append("8 GiB storage-modes worker did not stream blocks")
    if not storage["on_arrival_zero_disk_reads_with_unlinked_checkpoint"]:
        failures.append("on_arrival failed with unlinked checkpoint")
    if not storage["merged_host_re_reads_checkpoint"]:
        failures.append("merged_host did not re-read checkpoint on change")
    if storage["lora_effect_max_diff_from_unmerged"] < 1e-3:
        failures.append("merged LoRA did not change model output")
    given_back = storage["merged_host_given_back"]
    if not given_back["held_host_bytes_parked"] or given_back["held_host_bytes_after"]:
        failures.append(f"merged_host weights were not all given back when asked for: {given_back}")
    # After everything was given back, the host holds the model once. The first merge must
    # not hold more: the copies it was made from are not kept beside the merged ones.
    one_copy = storage["merged_host_file_pairs"]["given_back"]["held_host_bytes_parked"]
    if given_back["held_host_bytes_parked"] > 1.1 * one_copy:
        failures.append(
            f"merged_host held {given_back['held_host_bytes_parked']} bytes on the host for a model of {one_copy}"
        )
    if not storage["merged_host_changed_lora_file_refused"]:
        failures.append("merged_host merged a changed LoRA file again into blocks given back")
    oa_factors = storage["on_arrival_factors"]
    if oa_factors["given_back"]["held_host_bytes_parked"] < one_copy + oa_factors["lora_file_bytes"] // 4:
        failures.append(
            f"on_arrival LoRA factors are not counted with the host copies: {oa_factors['given_back']} "
            f"for a model of {one_copy}"
        )
    if oa_factors["given_back"]["held_host_bytes_after"]:
        failures.append(f"on_arrival LoRA factors were not given back when asked for: {oa_factors['given_back']}")
    if oa_factors["vs_first_on_arrival_max_abs_diff"] != 0.0 or oa_factors["after_given_back_vs_before_max_abs_diff"] != 0.0:
        failures.append(f"on_arrival after its factors were given back changed the model's output: {oa_factors}")
    if oa_factors["after_park_vs_before_max_abs_diff"] != 0.0:
        failures.append(
            f"on_arrival after the model left the device and came back changed the model's output: {oa_factors}"
        )
    if not oa_factors["changed_lora_file_refused"]:
        failures.append("on_arrival read its factors again from a LoRA file that had changed")
    if oa_factors["set_anew_vs_before_max_abs_diff"] != 0.0:
        failures.append(f"on_arrival set anew after a refused LoRA file changed the model's output: {oa_factors}")
    if not storage["pair_without_file_refused"]:
        failures.append("a LoRA pair that names no file was accepted")
    if not storage["merged_host_pairs_held_in_tensors"]["written_to_one_file_of_its_own"]:
        failures.append("a LoRA held in tensors was not written to a file of its own")
    same_as = "vs_path_max_abs_diff"
    for key in ("merged_host_file_pairs", "merged_host_pairs_held_in_tensors"):
        got = storage[key]
        if got["matched_sites"] != storage["matched_sites"]["merged_host_0.5"]:
            failures.append(f"{key} matched {got['matched_sites']} sites")
        if got[same_as] != 0.0 or got["after_given_back_vs_before_max_abs_diff"] != 0.0:
            failures.append(f"{key} changed the model's output: {got}")
        if not got["given_back"]["held_host_bytes_parked"] or got["given_back"]["held_host_bytes_after"]:
            failures.append(f"{key}: weights were not all given back when asked for: {got['given_back']}")
    for k in (
        "on_arrival_clear_vs_base_max_abs_diff",
        "merged_host_1.0_vs_on_arrival_1.0_max_abs_diff",
        "merged_host_0.5_vs_on_arrival_0.5_max_abs_diff",
        "merged_host_0.5_after_given_back_vs_before_max_abs_diff",
        "merged_host_0.5_set_anew_vs_before_max_abs_diff",
        "merged_host_clear_vs_base_max_abs_diff",
    ):
        if storage[k] != 0.0:
            failures.append(f"storage-modes {k} = {storage[k]} (expected 0.0)")
    for k in ("refused", "kernel_fallback_bytes", "unclassified_bytes"):
        if storage["end_pool"][k]:
            failures.append(f"storage-modes pool {k} = {storage['end_pool'][k]}")

    # 2. Extra model paths YAML exposing both loras directories for ComfyUI server runs
    tmp_cfg, paths_yaml, models_root = write_model_paths_yaml(args)

    # 3. Mixed per-LoRA ComfyUI server fidelity (`Load LoRA` + `Load LoRA (Bypass)`)
    mixed = asyncio.run(run_mixed_server_fidelity(args, paths_yaml, log_dir))
    for eq_name, eq_list in mixed["equality"].items():
        for idx, eq in enumerate(eq_list):
            if not eq["equal"]:
                failures.append(f"mixed fidelity {eq_name} tensor {idx}: max_abs_diff={eq['max_abs_difference']}")
    # Single-step turbo+rank16 bypass baseline against `--fp32-unet` (handoff README: turbo alone
    # scores 0.99435 / 0.97861 with +/-0.009 audio rounding variance; stock ComfyUI INT8 scores
    # ~0.84 / 0.91 because INT8 requantization loses small turbo LoRA updates).
    bypass_floors = (0.990, 0.970)
    for idx, comp in enumerate(mixed["comparisons"]["bypass_whole_card_vs_fp32_ref"]):
        floor_v = bypass_floors[min(idx, len(bypass_floors) - 1)]
        if comp["cosine_similarity"] < floor_v:
            failures.append(
                f"default bypass mixed fidelity tensor {idx} cosine {comp['cosine_similarity']:.6f} < {floor_v} vs --fp32-unet"
            )
        comfy_cos = mixed["comparisons"]["comfy_int8_vs_fp32_ref"][idx]["cosine_similarity"]
        if comp["cosine_similarity"] <= comfy_cos:
            failures.append(
                f"default bypass mixed fidelity tensor {idx} cosine {comp['cosine_similarity']:.6f} <= stock ComfyUI INT8 {comfy_cos:.6f}"
            )
    merge_vs_comfy_floors = (0.995, 0.980)
    for mode_tag in ("on_arrival_whole_card_vs_comfy_int8", "merged_host_whole_card_vs_comfy_int8"):
        for idx, comp in enumerate(mixed["comparisons"][mode_tag]):
            floor_v = merge_vs_comfy_floors[min(idx, len(merge_vs_comfy_floors) - 1)]
            if comp["cosine_similarity"] < floor_v:
                failures.append(
                    f"{mode_tag} tensor {idx} cosine {comp['cosine_similarity']:.6f} < {floor_v} vs stock ComfyUI INT8"
                )
    for tag, pool in mixed["pools"].items():
        for k in ("refused", "kernel_fallback_bytes", "unclassified_bytes"):
            if pool[k]:
                failures.append(f"mixed server {tag}: pool {k} = {pool[k]}")

    # A LoRA from ComfyUI's own loader, merged into the host copies, is given back with them.
    stock_loader = asyncio.run(run_stock_loader_gives_host_memory_back(args, paths_yaml, log_dir))
    given_back = stock_loader["given_back"]
    if not given_back["held_host_bytes_parked"] or given_back["held_host_bytes_after"]:
        failures.append(f"merged_host with ComfyUI's LoRA loader: weights were not all given back: {given_back}")
    if given_back["held_host_bytes_parked"] > 1.1 * one_copy:
        failures.append(
            f"merged_host with ComfyUI's LoRA loader held {given_back['held_host_bytes_parked']} bytes "
            f"on the host for a model of {one_copy}"
        )
    if stock_loader["merged_as_weights_arrive_instead"]:
        failures.append("merged_host with ComfyUI's LoRA loader: the LoRA was not read from its file")
    for idx, eq in enumerate(stock_loader["second_run_vs_first"]):
        if not eq["equal"]:
            failures.append(
                f"merged_host with ComfyUI's LoRA loader: tensor {idx} differs after host memory was given back: {eq}"
            )

    # A LoRA merged on arrival is merged again when the diffusion model comes back to the
    # device after another model took its place.
    oa_return = asyncio.run(run_on_arrival_after_model_left_device(args, paths_yaml, log_dir))
    failures.extend(on_arrival_after_model_left_device_failures(oa_return))

    # 4. Real ComfyUI server step-time benchmark (`client.py`, 8-step turbo LoRA)
    # Symlink turbo LoRA into a temporary models tree so `client.py`'s own `extra_model_paths.yaml` sees it.
    models_overlay = tmp_cfg / "models"
    models_overlay.mkdir(parents=True, exist_ok=True)
    for sub in ("diffusion_models", "checkpoints", "text_encoders", "vae"):
        src_sub = models_root / sub
        if src_sub.exists():
            os.symlink(src_sub, models_overlay / sub)
    loras_overlay = models_overlay / "loras"
    loras_overlay.mkdir(parents=True, exist_ok=True)
    os.symlink(Path(args.turbo_lora).resolve(), loras_overlay / Path(args.turbo_lora).name)
    os.symlink(Path(args.secondary_lora).resolve(), loras_overlay / Path(args.secondary_lora).name)

    turbo_wf = make_turbo_lora_workflow(
        HERE / "workflows" / "minimax_h3.json",
        Path(args.turbo_lora).name,
        tmp_cfg / "minimax_h3_turbo_8step.json",
    )

    server_speeds: dict[str, dict] = {}
    for lvl_name, left in (("whole_card", None), ("8gib", 8.0)):
        # Compare stock ComfyUI vs `on_arrival` (ComfyUI's way, per handoff doc)
        oa_receipt_path = out_dir / f"minimax_h3_lora_on_arrival_{lvl_name}.json"
        env_oa = dict(os.environ, DINKSTER_LORA_MERGE_MODE="on_arrival")
        cmd_oa = [
            args.python,
            str(HERE / "client.py"),
            "--comfy-dir",
            args.comfy_dir,
            "--models-dir",
            str(models_overlay),
            "--workflow",
            str(turbo_wf),
            "--ffi-lib",
            args.ffi_lib,
            "--python",
            args.python,
            "--port",
            str(args.port),
            "--runs",
            "1",
            "--sides",
            "comfy,runtime",
            "--out",
            str(oa_receipt_path),
        ]
        if left is not None:
            cmd_oa += ["--left-gib", str(left)]
        print("+", shlex.join(cmd_oa), "(DINKSTER_LORA_MERGE_MODE=on_arrival)", flush=True)
        subprocess.run(cmd_oa, check=True, env=env_oa)
        oa_rec = json.loads(oa_receipt_path.read_text())

        # Also measure `merged_host` runtime side at the same level
        mh_receipt_path = out_dir / f"minimax_h3_lora_merged_host_{lvl_name}.json"
        env_mh = dict(os.environ, DINKSTER_LORA_MERGE_MODE="merged_host")
        cmd_mh = [
            args.python,
            str(HERE / "client.py"),
            "--comfy-dir",
            args.comfy_dir,
            "--models-dir",
            str(models_overlay),
            "--workflow",
            str(turbo_wf),
            "--ffi-lib",
            args.ffi_lib,
            "--python",
            args.python,
            "--port",
            str(args.port),
            "--runs",
            "1",
            "--sides",
            "runtime",
            "--out",
            str(mh_receipt_path),
        ]
        if left is not None:
            cmd_mh += ["--left-gib", str(left)]
        print("+", shlex.join(cmd_mh), "(DINKSTER_LORA_MERGE_MODE=merged_host)", flush=True)
        subprocess.run(cmd_mh, check=True, env=env_mh)
        mh_rec = json.loads(mh_receipt_path.read_text())

        for mode_label, rec in (("on_arrival", oa_rec), ("merged_host", mh_rec)):
            r = rec["runs"]["runtime"][0]
            end = r["runtime_pool"]
            mids = [r[p]["mid_sampler"] for p in ("first_prompt", "second_prompt")] + [
                r[p]["late_sampler"] for p in ("first_prompt", "second_prompt")
            ]
            if end["refused"]:
                failures.append(f"{lvl_name} {mode_label}: refused={end['refused']}")
            if end["kernel_fallback_bytes"]:
                failures.append(f"{lvl_name} {mode_label}: kernel_fallback_bytes={end['kernel_fallback_bytes']}")
            for s in mids + [end]:
                if s["unclassified_bytes"]:
                    failures.append(f"{lvl_name} {mode_label}: unclassified_bytes={s['unclassified_bytes']}")
            beside = {s["context_allocated_bytes"] - sum(s[k] for k in HELD) for s in mids + [end]}
            if len(beside) != 1:
                failures.append(f"{lvl_name} {mode_label}: context overhead varied: {sorted(beside)}")
            for p in ("first_prompt", "second_prompt"):
                calls = r[p]["late_sampler"]["driver_calls"] - r[p]["mid_sampler"]["driver_calls"]
                if calls:
                    failures.append(f"{lvl_name} {mode_label} {p}: {calls} steady-state driver calls")

        comfy_s = oa_rec["summary"]["comfy"]
        oa_s = oa_rec["summary"]["runtime"]
        mh_s = mh_rec["summary"]["runtime"]
        tol = tolerance_ms(comfy_s, oa_s)
        if oa_s["steady_step_ms_median"] - comfy_s["steady_step_ms_median"] > tol:
            failures.append(
                f"{lvl_name}: on_arrival step {oa_s['steady_step_ms_median']:.0f} ms slower than stock ComfyUI "
                f"{comfy_s['steady_step_ms_median']:.0f} ms (tol {tol:.0f} ms)"
            )
        server_speeds[lvl_name] = {
            "device_memory_left_gib": left,
            "comfy_step_ms": comfy_s["steady_step_ms_median"],
            "on_arrival_step_ms": oa_s["steady_step_ms_median"],
            "merged_host_step_ms": mh_s["steady_step_ms_median"],
            "on_arrival_verdict_vs_comfy": verdict(comfy_s, oa_s),
            "merged_host_verdict_vs_comfy": verdict(comfy_s, mh_s),
        }

    summary = {
        "test": "opt-in static LoRA merge modes (on_arrival and merged_host) and per-LoRA node selection on MiniMax-H3",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": shlex.join(sys.argv),
        "dinkster_runtime_commit": git_head(REPO),
        "comfyui_commit": git_head(Path(args.comfy_dir)),
        "ffi_lib_sha256": sha256_file(Path(args.ffi_lib)),
        "source_counts": counts,
        "storage_modes_streaming_8gib": storage,
        "mixed_per_lora_server_fidelity": {
            "comparisons": mixed["comparisons"],
            "equality": mixed["equality"],
        },
        "merged_host_with_comfyui_lora_loader": stock_loader,
        "on_arrival_after_model_left_device": oa_return,
        "server_step_times_turbo_8step": server_speeds,
        "failures": failures,
        "passed": not failures,
    }
    summary_path = out_dir / "minimax_h3_lora_merge_modes_test.json"
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    for line in failures:
        print("FAIL:", line)
    print("PASSED" if not failures else f"FAILED ({len(failures)})", "->", summary_path)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
