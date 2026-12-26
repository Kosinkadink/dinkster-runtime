"""CPU-only reading of the rounded-weight runs of the changed-prompt job (seed 1065).

    python analyze_round.py RUNS OUT_JSON

RUNS holds stock-traced and native-control of capture.sh and native-control-repeat,
native-control-round and native-control-round-weights of capture_round.sh, each with its
-tap and -trace folders. All native runs were given stock's recorded conditioning
rounded to BF16. Guards first: the repeat on the new build must reproduce the earlier
control bit for bit (MP4 and every traced state and prediction), both control notes of
every run must say passed, and the armed runs must have noted exactly the twelve float32
tensors (the six weights in the weights-only run) as rounded. Then each rounded run's
predictions and states against stock, beside the control's. Distances are relative RMS
against stock.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

runs, out_path = Path(sys.argv[1]), Path(sys.argv[2])
STEPS = 20
CONTROL, REPEAT, ROUND = "native-control", "native-control-repeat", "native-control-round"
WEIGHTS = "native-control-round-weights"
ARMED = {ROUND: lambda name: True, WEIGHTS: lambda name: name.endswith(".weight")}
ISLAND = {f"{layer}.{part}" for layer in (
    "time_embedder.proj_in", "time_embedder.proj_out", "video_patch_proj", "audio_patch_proj",
    "final_layer.video_out", "final_layer.audio_out") for part in ("weight", "bias")}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mp4(name: str) -> list[str]:
    return [sha(p) for p in sorted((runs / name / "outputs").rglob("*.mp4"))]


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def r(value: float, digits: int = 5) -> float:
    return round(float(value), digits)


VIDEO = tuple(np.load(runs / f"{CONTROL}-tap/sample_av_video-0.npy", mmap_mode="r").shape[-4:])
AUDIO = tuple(np.load(runs / f"{CONTROL}-tap/sample_av_audio-0.npy", mmap_mode="r").shape[-3:])
NV, NA = int(np.prod(VIDEO)), int(np.prod(AUDIO))
FRAMES = range(VIDEO[1])


def stock_state(name: str) -> tuple[np.ndarray, np.ndarray]:
    packed = np.fromfile(runs / "stock-traced-trace" / f"c0.{name}.f32", dtype="<f4")
    assert packed.size == NV + NA, (name, packed.size)
    return packed[:NV].reshape(VIDEO).astype(np.float64), packed[NV:].reshape(AUDIO).astype(np.float64)


def native_state(run: str, name: str, step: int) -> tuple[np.ndarray, np.ndarray]:
    folder = runs / f"{run}-trace"
    video = np.fromfile(folder / f"{name}-{step:02d}.video.f32", dtype="<f4")
    audio = np.fromfile(folder / f"{name}-{step:02d}.audio.f32", dtype="<f4")
    assert video.size == NV and audio.size == NA, (name, step, video.size, audio.size)
    return video.reshape(VIDEO).astype(np.float64), audio.reshape(AUDIO).astype(np.float64)


def notes_pass(run: str) -> bool:
    notes = [json.load(open(p)) for p in sorted((runs / f"{run}-tap").glob("control_*.json"))]
    return len(notes) == 2 and all(n.get("passed") is True for n in notes)


# ---------------- guards
traced = sorted(p.name for p in (runs / f"{CONTROL}-trace").glob("*.f32"))


def rounding(run: str) -> dict:
    lines = [json.loads(line) for line in open(runs / f"{run}-rounded.jsonl")]
    names = sorted({line["name"] for line in lines})
    return {
        "tensors": names, "reads": len(lines), "processes": len({line["pid"] for line in lines}),
        "values_changed_fraction": {
            name: r(max(line["changed"] / line["values"] for line in lines if line["name"] == name), 4)
            for name in names},
    }


guards: dict = {
    "control_mp4": mp4(CONTROL), "repeat_mp4": mp4(REPEAT), "round_mp4": mp4(ROUND), "weights_mp4": mp4(WEIGHTS),
    "error_files": sorted(str(p.relative_to(runs)) for run in (REPEAT, ROUND, WEIGHTS)
                          for p in runs.glob(f"{run}-t*/error*")),
    "repeat_trace_files": len(traced),
    "repeat_trace_files_differing_from_control": [
        name for name in traced
        if not (runs / f"{REPEAT}-trace" / name).is_file()
        or sha(runs / f"{REPEAT}-trace" / name) != sha(runs / f"{CONTROL}-trace" / name)],
    "control_notes_pass": {run: notes_pass(run) for run in (CONTROL, REPEAT, ROUND, WEIGHTS)},
    "injection_equal": json.load(open(runs / "injection-round.json")) == json.load(open(runs / "injection.json")),
    "rounding": {run: rounding(run) for run in ARMED},
    "repeat_noted_no_rounding": not (runs / f"{REPEAT}-rounded.jsonl").exists(),
}
guards["repeat_equals_control"] = bool(
    guards["repeat_mp4"] == guards["control_mp4"] != [] and len(traced) == 4 * STEPS + 4
    and not guards["repeat_trace_files_differing_from_control"])
guards["all_pass"] = bool(
    guards["repeat_equals_control"] and not guards["error_files"] and all(guards["control_notes_pass"].values())
    and guards["injection_equal"]
    and all(set(guards["rounding"][run]["tensors"]) == {name for name in ISLAND if wanted(name)}
            and all(v > 0 for v in guards["rounding"][run]["values_changed_fraction"].values())
            for run, wanted in ARMED.items()))
out: dict = {"guards": guards}
json.dump(out, open(out_path, "w"), indent=1)
if not guards["all_pass"]:
    print(json.dumps(guards, indent=1))
    print("GUARDS FAILED: nothing interpreted")
    sys.exit(2)

# ---------------- the two runs against stock
stock_x = [stock_state(f"x-{i:02d}") for i in range(STEPS)]
stock_den = [stock_state(f"denoised-{i:02d}") for i in range(STEPS)]
stock_return = stock_state("x_return")
sides = {}
for run in (CONTROL, ROUND, WEIGHTS):
    x = [native_state(run, "x", i) for i in range(STEPS)]
    den = [native_state(run, "denoised", i) for i in range(STEPS)]
    end = native_state(run, "x_end", STEPS)
    sides[run] = (x, den, end)
    out[run] = {
        "initial_noise_bit_equal_to_stock": [
            bool(np.array_equal(x[0][w].astype(np.float32), stock_x[0][w].astype(np.float32))) for w in (0, 1)],
        "steps": [{
            "step": i,
            "state_video": r(rel(x[i][0], stock_x[i][0])), "prediction_video": r(rel(den[i][0], stock_den[i][0])),
            "state_audio": r(rel(x[i][1], stock_x[i][1])), "prediction_audio": r(rel(den[i][1], stock_den[i][1])),
        } for i in range(STEPS)],
        "step_0_prediction_by_latent_frame_video": [
            r(rel(den[0][0][:, t], stock_den[0][0][:, t]), 3) for t in FRAMES],
        "end_state_video": r(rel(end[0], stock_return[0])), "end_state_audio": r(rel(end[1], stock_return[1])),
        "end_state_video_by_latent_frame": [r(rel(end[0][:, t], stock_return[0][:, t]), 3) for t in FRAMES],
    }

# ---------------- what the rounding alone moves, and the scale of stock's own instability
difference = lambda run, w: sides[run][1][0][w] - stock_den[0][w]  # noqa: E731
own = sides[CONTROL][1][0]
for run in ARMED:
    given = sides[run][1][0]
    out[run]["step_0_prediction_against_control"] = {
        "video": r(rel(given[0], own[0])), "audio": r(rel(given[1], own[1])),
        "video_by_latent_frame": [r(rel(given[0][:, t], own[0][:, t]), 3) for t in FRAMES]}
    out[run]["step_0_error_cosine_against_control_error"] = [
        r(float((difference(run, w) * difference(CONTROL, w)).sum()
                / (np.linalg.norm(difference(run, w)) * np.linalg.norm(difference(CONTROL, w)))), 4) for w in (0, 1)]
both, weights = sides[ROUND][1][0], sides[WEIGHTS][1][0]
out["step_0_prediction_weights_only_against_weights_and_biases"] = {
    "video": r(rel(weights[0], both[0])), "audio": r(rel(weights[1], both[1]))}
out["stock_prediction_step_1_against_step_0_video"] = r(rel(stock_den[1][0], stock_den[0][0]))
json.dump(out, open(out_path, "w"), indent=1)
print("guards pass; written", out_path)
