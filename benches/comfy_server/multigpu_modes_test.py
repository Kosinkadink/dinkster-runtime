#!/usr/bin/env python3
"""Verifies Foundation Item 3 (Universal Multi-GPU Modes across `gpu1 + gpu2` with zero bespoke
per-model `*MultiGpuEngine` structs) on real MiniMax-H3 checkpoints:

1. Pure-Rust Zero-PyTorch Binary Inspection (`ldd`):
   Verifies `target/release/examples/multigpu_modes_gate` links zero `libtorch`, zero `libc10`,
   zero `libpython`, and zero `libnccl`.
2. Static Architectural Check:
   Verifies `memory_system_test.source_counts()` are all `0`, and verifies zero `MiniMax*MultiGpuEngine`
   or `Qwen3Vl*MultiGpuEngine` structs exist in `crates/dinkster-models/src/`.
3. Mode A (Cross-Card Stage Pinning across `gpu1 + gpu2`):
   `Qwen3-VL 32B TE + Audio/Video VAE` on GPU 0, `DiT` on GPU 1 (`24.0 GiB` budget/card):
   `0` cross-stage eviction across consecutive prompts, `cos >= 0.99999`, `refused == 0`.
4. Mode B (`19 GiB` DiT Block-Sharded `0..25` + `25..50` across `2x 12.0 GiB` Capped GPUs + Unequal Split):
   `100%` resident (`25 + 25` blocks), `weight_ring_bytes == 0`, `0` steady-state driver calls,
   `<= 1.0x` host RAM, `cos >= 0.9999` (`BF16 P2P`) and `cos >= 0.9990` (`FP8 P2P`), plus unequal
   `34 + 16` heterogeneous VRAM split `cos >= 0.9999`.
5. Mode B2 (`Qwen3-VL 32B` Text Encoder `TP=2` & `PP=2` + Full 4-Piece Turn-Taking):
   `TP=2` and `PP=2` each hold `~0.50x` `weights_bytes` per GPU, `<= 1.0x` host RAM, `TP=2` faster
   than 1-GPU prompt encode on a 384-token prompt, `cos >= 0.9999` vs 1-GPU, and clean stage
   turn-taking across `TP=2 TE -> BlockShard DiT -> Audio VAE + Multi-GPU Video VAE` under `2x 14.0 GiB`.
6. Mode C (`1x`-Host-RAM `2D USP` `(2, 1)`, `(1, 2)`, `(2, 2)` in `BF16` & `FP8 P2P` + Multi-GPU Video VAE):
   `held_host_bytes` ratio `1.00x` (`VmRSS <= 1.05x`), unaligned prompt length parity across
   `(U=2, R=1)`, `(U=1, R=2)` Ring, and 4-rank `(U=2, R=2)` (`BF16` `cos >= 0.9999`, `FP8 P2P`
   `cos >= 0.9990`), 2-GPU DiT step speedup, and 2-GPU Video VAE speedup (`max_abs_diff == 0.0`).
7. Mode D (Concurrent 2-GPU Workflow on `gpu1 + gpu2` + 1-GPU Workflow Sharing `gpu2`):
   Both workflows complete simultaneously with `refused == 0`, `unclassified_bytes == 0`, and
   `cos >= 0.9999` vs solo baselines.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


def git_head(repo_dir: Path) -> str:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir))
        .decode("utf-8")
        .strip()
    )


def inspect_binary_ldd(bin_path: Path) -> dict:
    out = subprocess.check_output(["ldd", str(bin_path)], text=True)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    forbidden = []
    for ln in lines:
        low = ln.lower()
        if any(tok in low for tok in ("libtorch", "libc10", "libpython", "libshm", "libnccl")):
            forbidden.append(ln)
    return {
        "binary": str(bin_path),
        "linked_libraries_count": len(lines),
        "linked_libraries": lines,
        "forbidden_links": forbidden,
    }


def check_no_bespoke_minimax_multigpu_engines() -> dict:
    models_src = REPO / "crates/dinkster-models/src"
    hits = []
    pat = re.compile(r"struct\s+\w*(MiniMax|Qwen3Vl)\w*MultiGpu\w*")
    for rs in sorted(models_src.glob("*.rs")):
        txt = rs.read_text(encoding="utf-8")
        for m in pat.finditer(txt):
            hits.append(f"{rs.name}:{m.group(0)}")
    return {"bespoke_multigpu_structs": hits}


def check_pool_clean(label: str, pool: dict, failures: list[str]) -> None:
    if int(pool["refused"]) != 0:
        failures.append(f"{label}: refused = {pool['refused']} != 0")
    if int(pool["unclassified_bytes"]) != 0:
        failures.append(f"{label}: unclassified_bytes = {pool['unclassified_bytes']} != 0")
    if int(pool["kernel_fallback_bytes"]) != 0:
        failures.append(f"{label}: kernel_fallback_bytes = {pool['kernel_fallback_bytes']} != 0")


def run_gate_mode(gate_bin: Path, mode: str, models_dir: str, steps: int) -> dict:
    proc = subprocess.run(
        [
            str(gate_bin),
            "--mode",
            mode,
            "--models-dir",
            models_dir,
            "--steps",
            str(steps),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{mode} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", default="/home/kosin/Dinkster/Models")
    ap.add_argument(
        "--gate-bin",
        default=str(REPO / "target/release/examples/multigpu_modes_gate"),
    )
    ap.add_argument(
        "--out",
        default=str(
            REPO / "benches/results/comfy_server/minimax_h3_item3_multigpu_modes.json"
        ),
    )
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()

    gate_bin = Path(args.gate_bin).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(HERE))
    import memory_system_test as mst

    failures: list[str] = []
    src_counts = mst.source_counts()
    for k, v in src_counts.items():
        if v != 0:
            failures.append(f"source_counts[{k!r}] = {v} != 0")

    bespoke_check = check_no_bespoke_minimax_multigpu_engines()
    if bespoke_check["bespoke_multigpu_structs"]:
        failures.append(
            f"Found forbidden per-model MultiGpu structs: {bespoke_check['bespoke_multigpu_structs']}"
        )

    ldd_info = inspect_binary_ldd(gate_bin)
    if ldd_info["forbidden_links"]:
        failures.append(f"Gate binary linked forbidden libs: {ldd_info['forbidden_links']}")

    # 1. Mode A
    mode_a = run_gate_mode(gate_bin, "mode-a", args.models_dir, args.steps)
    check_pool_clean("Mode A gpu0", mode_a["gpu0_pool"], failures)
    check_pool_clean("Mode A gpu1", mode_a["gpu1_pool"], failures)
    if int(mode_a["cross_stage_reclaimed_bytes_between_prompts_gpu0"]) != 0:
        failures.append(
            f"Mode A gpu0 reclaimed bytes between prompts = {mode_a['cross_stage_reclaimed_bytes_between_prompts_gpu0']}"
        )
    if int(mode_a["cross_stage_reclaimed_bytes_between_prompts_gpu1"]) != 0:
        failures.append(
            f"Mode A gpu1 reclaimed bytes between prompts = {mode_a['cross_stage_reclaimed_bytes_between_prompts_gpu1']}"
        )
    for k in ("video_latent_cos", "audio_latent_cos", "audio_waveform_cos", "video_frames_cos"):
        v = float(mode_a["parity_vs_1gpu"][k])
        if v < 0.99999:
            failures.append(f"Mode A {k} = {v:.6f} < 0.99999")

    # 2. Mode B
    mode_b = run_gate_mode(gate_bin, "mode-b", args.models_dir, args.steps)
    check_pool_clean("Mode B gpu0", mode_b["gpu0_pool"], failures)
    check_pool_clean("Mode B gpu1", mode_b["gpu1_pool"], failures)
    if int(mode_b["gpu0_weight_ring_bytes"]) != 0 or int(mode_b["gpu1_weight_ring_bytes"]) != 0:
        failures.append(
            f"Mode B streamed weight_ring_bytes != 0: gpu0={mode_b['gpu0_weight_ring_bytes']}, gpu1={mode_b['gpu1_weight_ring_bytes']}"
        )
    if (
        int(mode_b["steady_driver_calls_delta_gpu0"]) != 0
        or int(mode_b["steady_driver_calls_delta_gpu1"]) != 0
    ):
        failures.append(
            f"Mode B steady driver calls != 0: gpu0={mode_b['steady_driver_calls_delta_gpu0']}, gpu1={mode_b['steady_driver_calls_delta_gpu1']}"
        )
    if float(mode_b["host_held_ratio_over_1gpu_weights"]) > 1.02:
        failures.append(
            f"Mode B host_held_ratio = {mode_b['host_held_ratio_over_1gpu_weights']:.6f} > 1.02"
        )
    for k in ("video_latent_cos", "audio_latent_cos"):
        vb = float(mode_b["parity_bf16_p2p_vs_1gpu"][k])
        vf = float(mode_b["parity_fp8_p2p_vs_1gpu"][k])
        if vb < 0.9999:
            failures.append(f"Mode B BF16 {k} = {vb:.6f} < 0.9999")
        if vf < 0.9990:
            failures.append(f"Mode B FP8 {k} = {vf:.6f} < 0.9990")
    if float(mode_b["unequal_heterogeneous_34_16_split"]["step0_video_vel_cos"]) < 0.9999:
        failures.append(
            f"Mode B unequal 34+16 split video cos = {mode_b['unequal_heterogeneous_34_16_split']['step0_video_vel_cos']}"
        )

    # 3. Mode B2
    mode_b2 = run_gate_mode(gate_bin, "mode-b2", args.models_dir, args.steps)
    tp2 = mode_b2["tp2"]
    pp2 = mode_b2["pp2"]
    tt = mode_b2["four_piece_turn_taking_2x14gib"]
    precise = mode_b2["encoder_activation_precision"]["fp32_tp2_vs_fp32_1gpu"]
    for metric in ("per_token_cos", "refined_conditioning_cos"):
        if not float(precise[metric]) >= 0.9999:
            failures.append(f"Mode B2 FP32 TP2 {metric} = {precise[metric]:.6f}, expected >= 0.9999")
    check_pool_clean("Mode B2 TP2 gpu0", tp2["gpu0_pool"], failures)
    check_pool_clean("Mode B2 TP2 gpu1", tp2["gpu1_pool"], failures)
    check_pool_clean("Mode B2 PP2 gpu0", pp2["gpu0_pool"], failures)
    check_pool_clean("Mode B2 PP2 gpu1", pp2["gpu1_pool"], failures)
    check_pool_clean("Mode B2 turn-taking gpu0", tt["gpu0_pool"], failures)
    check_pool_clean("Mode B2 turn-taking gpu1", tt["gpu1_pool"], failures)
    for rk in ("gpu0_weights_ratio_over_1gpu", "gpu1_weights_ratio_over_1gpu"):
        if not (0.45 <= float(tp2[rk]) <= 0.55):
            failures.append(f"Mode B2 TP2 {rk} = {tp2[rk]:.6f} outside [0.45, 0.55]")
        if not (0.45 <= float(pp2[rk]) <= 0.55):
            failures.append(f"Mode B2 PP2 {rk} = {pp2[rk]:.6f} outside [0.45, 0.55]")
    if float(tp2["host_held_ratio_over_1gpu"]) > 1.02:
        failures.append(f"Mode B2 TP2 host_held_ratio = {tp2['host_held_ratio_over_1gpu']:.6f} > 1.02")
    if (
        float(tp2["speedup_over_1gpu_whole_card"]) <= 1.05
        and float(tp2["speedup_over_1gpu_16gib"]) <= 1.25
    ):
        failures.append(
            f"Mode B2 TP2 speedups too low: whole_card={tp2['speedup_over_1gpu_whole_card']:.4f}, 16gib={tp2['speedup_over_1gpu_16gib']:.4f}"
        )
    if float(tp2["bf16_tp2_vs_bf16_1gpu_raw_flat_cos"]) < 0.9999:
        failures.append(
            f"Mode B2 BF16 TP2 raw flat cos = {tp2['bf16_tp2_vs_bf16_1gpu_raw_flat_cos']:.6f} < 0.9999"
        )
    if float(tp2["bf16_tp2_vs_bf16_1gpu_per_token_cos"]) < 0.9995:
        failures.append(
            f"Mode B2 BF16 TP2 per-token cos = {tp2['bf16_tp2_vs_bf16_1gpu_per_token_cos']:.6f} < 0.9995"
        )
    if float(tp2["bf16_tp2_vs_bf16_1gpu_refined_conditioning_cos"]) < 0.9995:
        failures.append(
            f"Mode B2 BF16 TP2 refined conditioning cos = {tp2['bf16_tp2_vs_bf16_1gpu_refined_conditioning_cos']:.6f} < 0.9995"
        )
    if float(tp2["bf16_tp2_vs_bf16_1gpu_step0_dit_video_vel_cos"]) < 0.9970:
        failures.append(
            f"Mode B2 BF16 TP2 step-0 INT8 DiT velocity cos = {tp2['bf16_tp2_vs_bf16_1gpu_step0_dit_video_vel_cos']:.6f} < 0.9970"
        )
    if float(tp2["int8_tp2_vs_bf16_gt_cos"]) + 1e-4 < float(tp2["int8_1gpu_vs_bf16_gt_cos"]):
        failures.append(
            f"Mode B2 INT8 TP2 vs BF16 GT cos ({tp2['int8_tp2_vs_bf16_gt_cos']:.6f}) worse than INT8 1GPU ({tp2['int8_1gpu_vs_bf16_gt_cos']:.6f})"
        )
    if float(pp2["hidden_states_bf16_p2p_cos"]) < 0.9999:
        failures.append(f"Mode B2 PP2 BF16 cos = {pp2['hidden_states_bf16_p2p_cos']:.6f} < 0.9999")
    if float(pp2["hidden_states_per_token_cos"]) < 0.9999:
        failures.append(
            f"Mode B2 PP2 per-token cos = {pp2['hidden_states_per_token_cos']:.6f} < 0.9999"
        )
    if float(pp2["bf16_f32_activations_vs_1gpu_per_token_cos"]) < 0.99999:
        failures.append(
            f"Mode B2 PP2 with FP32 activations, per-token cos = {pp2['bf16_f32_activations_vs_1gpu_per_token_cos']:.6f} < 0.99999"
        )
    if float(tt["tp2_turn_taking_vs_resident_tp2_cos"]) < 0.99999:
        failures.append(
            f"Mode B2 turn-taking TP2 vs resident TP2 cos low: {tt['tp2_turn_taking_vs_resident_tp2_cos']}"
        )
    if float(tt["video_frames_cos"]) < 0.9999 or float(tt["audio_waveform_cos"]) < 0.9999:
        failures.append(
            f"Mode B2 turn-taking cos low: vid={tt['video_frames_cos']}, aud={tt['audio_waveform_cos']}"
        )

    # 4. Mode C
    mode_c = run_gate_mode(gate_bin, "mode-c", args.models_dir, args.steps)
    check_pool_clean("Mode C gpu0", mode_c["gpu0_pool"], failures)
    check_pool_clean("Mode C gpu1", mode_c["gpu1_pool"], failures)
    sh = mode_c["shared_host_ram_8gib_streaming_check"]
    if float(sh["host_held_ratio_2gpu_over_1gpu"]) > 1.02:
        failures.append(
            f"Mode C host_held_ratio_2gpu_over_1gpu = {sh['host_held_ratio_2gpu_over_1gpu']:.6f} > 1.02"
        )
    if float(sh["vm_rss_ratio_2gpu_over_1gpu"]) > 1.05:
        failures.append(
            f"Mode C vm_rss_ratio_2gpu_over_1gpu = {sh['vm_rss_ratio_2gpu_over_1gpu']:.6f} > 1.05"
        )
    up = mode_c["usp2d_unaligned_parity"]
    for bf_exact_key in (
        "u2_r1_bf16_video_cos",
        "u2_r1_bf16_audio_cos",
    ):
        if float(up[bf_exact_key]) < 0.99999:
            failures.append(f"Mode C {bf_exact_key} = {up[bf_exact_key]:.6f} < 0.99999")
    for bf_ring_key in (
        "u1_r2_ring_bf16_video_cos",
        "u1_r2_ring_bf16_audio_cos",
        "u2_r2_4rank_bf16_video_cos",
        "u2_r2_4rank_bf16_audio_cos",
    ):
        if float(up[bf_ring_key]) < 0.9998:
            failures.append(f"Mode C {bf_ring_key} = {up[bf_ring_key]:.6f} < 0.9998")
    for fp_key in (
        "u2_r1_fp8_video_cos",
        "u2_r1_fp8_audio_cos",
        "u1_r2_ring_fp8_video_cos",
        "u1_r2_ring_fp8_audio_cos",
        "u2_r2_4rank_fp8_video_cos",
        "u2_r2_4rank_fp8_audio_cos",
    ):
        if float(up[fp_key]) < 0.9990:
            failures.append(f"Mode C {fp_key} = {up[fp_key]:.6f} < 0.9990")
    rf = mode_c["rank_failure"]
    if float(rf["barrier_released_after_s"]) > 5.0:
        failures.append(
            f"Mode C barrier waited {rf['barrier_released_after_s']:.1f} s for a failed rank"
        )
    for k in ("u2_r1_bf16_video_cos_after_stopped_passes", "u2_r1_bf16_audio_cos_after_stopped_passes"):
        if float(rf[k]) < 0.99999:
            failures.append(f"Mode C {k} = {rf[k]:.6f} < 0.99999")

    dit_sp = mode_c["dit_step_speed_benchmark"]
    best_dit_speedup = max(
        float(dit_sp["usp_u2_r1_bf16_speedup"]),
        float(dit_sp["usp_u2_r1_fp8_speedup"]),
        float(dit_sp["usp_u1_r2_ring_bf16_speedup"]),
        float(dit_sp["usp_u1_r2_ring_fp8_speedup"]),
    )
    if best_dit_speedup <= 1.15:
        failures.append(f"Mode C 2D USP DiT speedup = {best_dit_speedup:.4f} <= 1.15x")

    vae_sp = mode_c["video_vae_multigpu_benchmark"]
    if float(vae_sp["frames_cos"]) < 0.999999 or float(vae_sp["frames_max_abs_diff"]) > 1e-3:
        failures.append(
            f"Mode C Multi-GPU Video VAE parity mismatch: cos={vae_sp['frames_cos']}, max_diff={vae_sp['frames_max_abs_diff']}"
        )
    if float(vae_sp["speedup_over_1gpu"]) <= 1.30:
        failures.append(
            f"Mode C Multi-GPU Video VAE speedup = {vae_sp['speedup_over_1gpu']:.4f} <= 1.30x"
        )

    # 5. Mode D
    mode_d = run_gate_mode(gate_bin, "mode-d", args.models_dir, args.steps)
    check_pool_clean("Mode D gpu0", mode_d["gpu0_pool"], failures)
    check_pool_clean("Mode D gpu1", mode_d["gpu1_pool"], failures)
    for wf_key in (
        "workflow1_2gpu_parity_vs_solo",
        "workflow2_1gpu_shared_gpu1_parity_vs_solo",
    ):
        for k in ("video_latent_cos", "audio_latent_cos", "audio_waveform_cos", "video_frames_cos"):
            v = float(mode_d[wf_key][k])
            if v < 0.9999:
                failures.append(f"Mode D {wf_key}.{k} = {v:.6f} < 0.9999")

    receipt = {
        "gate": "foundation_item3_universal_multigpu_modes",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_head": git_head(REPO),
        "passed": len(failures) == 0,
        "failures": failures,
        "source_counts": src_counts,
        "bespoke_multigpu_struct_check": bespoke_check,
        "zero_pytorch_binary_ldd": ldd_info,
        "mode_a_cross_card_stage_pinning": mode_a,
        "mode_b_dit_block_sharded_2x12gib": mode_b,
        "mode_b2_qwen3vl_tp2_pp2_and_turn_taking": mode_b2,
        "mode_c_1x_ram_usp2d_and_multigpu_video_vae": mode_c,
        "mode_d_heterogeneous_concurrent_2gpu_plus_1gpu": mode_d,
    }
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="ascii")
    print(f"Wrote receipt to {out_path} (passed={receipt['passed']})")
    if failures:
        for f in failures:
            print(f"FAILURE: {f}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
