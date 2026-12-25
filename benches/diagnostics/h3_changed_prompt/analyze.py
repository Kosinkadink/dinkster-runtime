"""CPU-only reading of the observed runs of the changed-prompt job (seed 1065): the first
stage at which Dinkster leaves stock ComfyUI.

    python analyze.py RUNS OUT_JSON

RUNS holds stock-fresh and native-fresh (nothing added), stock-traced and native-traced
(observed) and, when it ran, native-control (stock's conditioning injected), each with
its -tap and -trace folders. Guards first: an observed run counts only when its MP4 is
the unobserved run's, the taps wrote no error, and the trace's returned state is the
tapped sampler output. Then, in order: token ids, conditioning, sigmas, the state before
step 0 (the initial noise), each step's prediction and state, the returned latents and
the decoded opening frames. Distances are relative RMS against stock. Each side's solver
is replayed in float64 from its own recorded predictions, which shows the update rule
apart from the model.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

runs, out_path = Path(sys.argv[1]), Path(sys.argv[2])
STEPS = 20
out: dict = {}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mp4(name: str) -> list[str]:
    return [sha(p) for p in sorted((runs / name / "outputs").rglob("*.mp4"))]


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def r(value: float, digits: int = 5) -> float:
    return round(float(value), digits)


VIDEO = tuple(np.load(runs / "native-traced-tap/sample_av_video-0.npy", mmap_mode="r").shape[-4:])
AUDIO = tuple(np.load(runs / "native-traced-tap/sample_av_audio-0.npy", mmap_mode="r").shape[-3:])
NV, NA = int(np.prod(VIDEO)), int(np.prod(AUDIO))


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


def replay_error(states: list, predictions: list, sigmas: np.ndarray, last: np.ndarray, which: int) -> float:
    """Largest relative error of res_multistep replayed in float64 from the recorded
    predictions against the recorded next states."""
    sig = sigmas.astype(np.float64)
    worst, old, old_down = 0.0, None, None
    for i in range(STEPS):
        x, den, down = states[i][which], predictions[i][which], sig[i + 1]
        if down == 0 or old is None:
            nxt = x + (x - den) / sig[i] * (down - sig[i])
        else:
            t, t_old, t_next, t_prev = -np.log(sig[i]), -np.log(old_down), -np.log(down), -np.log(sig[i - 1])
            h = t_next - t
            c2 = (t_prev - t_old) / h
            phi1 = np.expm1(-h) / (-h)
            phi2 = (phi1 - 1.0) / (-h)
            nxt = np.exp(-h) * x + h * ((phi1 - phi2 / c2) * den + (phi2 / c2) * old)
        target = states[i + 1][which] if i + 1 < STEPS else last
        worst = max(worst, rel(nxt, target))
        old, old_down = den, down
    return worst


# ---------------- guards
control = (runs / "native-control-trace").is_dir()
natives = ["native-traced", *(["native-control"] if control else [])]
guards: dict = {
    "stock_fresh_mp4": mp4("stock-fresh"), "stock_traced_mp4": mp4("stock-traced"),
    "native_fresh_mp4": mp4("native-fresh"), "native_traced_mp4": mp4("native-traced"),
    "error_files": sorted(str(p.relative_to(runs)) for p in runs.glob("*-t*/error*")),
}
guards["stock_traced_equals_fresh"] = guards["stock_traced_mp4"] == guards["stock_fresh_mp4"] != []
guards["native_traced_equals_fresh"] = guards["native_traced_mp4"] == guards["native_fresh_mp4"] != []
stock_log = [json.loads(line) for line in open(runs / "stock-traced-trace/steps.jsonl")]
guards["stock_trace_lines"] = len(stock_log)
guards["stock_trace_digests_verify"] = all(
    sha(runs / "stock-traced-trace" / line["file"]) == line["sha256"] for line in stock_log)
stock_return = stock_state("x_return")
tap_video = np.load(runs / "stock-traced-tap/sampler_output_video-0.npy")[0].astype(np.float64)
tap_audio = np.load(runs / "stock-traced-tap/sampler_output_audio-0.npy")[0].astype(np.float64)
scales = [float((s * t).sum() / (t * t).sum()) for s, t in zip(stock_return, (tap_video, tap_audio))]
guards["stock_return_over_tap_scale"] = [r(v, 6) for v in scales]
guards["stock_return_vs_tap_after_scale"] = [
    r(rel(s, k * t), 9) for s, k, t in zip(stock_return, scales, (tap_video, tap_audio))]
for run in natives:
    log = [json.loads(line) for line in open(runs / f"{run}-trace/steps.jsonl")]
    returned = native_state(run, "x_return", STEPS)
    guards[run] = {
        "trace_lines": len(log), "trace_processes": len({line["pid"] for line in log}),
        "return_equals_tap": [
            bool(np.array_equal(returned[0].astype(np.float32), np.load(runs / f"{run}-tap/sample_av_video-0.npy")[0])),
            bool(np.array_equal(returned[1].astype(np.float32), np.load(runs / f"{run}-tap/sample_av_audio-0.npy")[0]))],
    }
if control:
    notes = [json.load(open(p)) for p in sorted((runs / "native-control-tap").glob("control_*.json"))]
    guards["control_notes"] = [{k: n.get(k) for k in ("name", "passed", "encoder_sha256", "injected_sha256",
                                                      "positive_sha256", "refused")} for n in notes]
    guards["control_passed"] = len(notes) == 2 and all(n.get("passed") is True for n in notes)
    guards["native_control_mp4"] = mp4("native-control")
guards["all_pass"] = bool(
    guards["stock_traced_equals_fresh"] and guards["native_traced_equals_fresh"] and not guards["error_files"]
    and guards["stock_trace_lines"] == 3 + 2 * STEPS and guards["stock_trace_digests_verify"]
    and max(guards["stock_return_vs_tap_after_scale"]) < 1e-6
    and all(guards[run]["trace_lines"] == 2 * STEPS + 2 and guards[run]["trace_processes"] == 1
            and all(guards[run]["return_equals_tap"]) for run in natives)
    and (not control or guards["control_passed"]))
out["guards"] = guards
json.dump(out, open(out_path, "w"), indent=1)
if not guards["all_pass"]:
    print(json.dumps(guards, indent=1))
    print("GUARDS FAILED: nothing interpreted")
    sys.exit(2)

# ---------------- tokens
stock_tokens = json.load(open(runs / "stock-traced-tap/tokens-0.json"))
rows = {key: [[item[0] for item in batch] for batch in batches]
        for key, batches in stock_tokens["tokens"].items()
        if isinstance(batches, list) and batches and all(
            isinstance(batch, list) and all(isinstance(item, list) and item and isinstance(item[0], int) for item in batch)
            for batch in batches)}
native_ids = np.load(runs / "native-traced-tap/tokens-0.npy").tolist()
out["tokens"] = {
    "native_count": len(native_ids),
    "stock_counts": {key: [len(row) for row in value] for key, value in rows.items()},
    "equal": any(value == [native_ids] for value in rows.values()),
    "prompt_sha256_equal": json.load(open(runs / "native-traced-tap/tokens-0.json"))["note"]["prompt_sha256"]
    == stock_tokens["prompt_sha256"],
}

# ---------------- conditioning
stock_text = np.load(runs / "stock-traced-tap/conditioning-0.npy")[0].astype(np.float64)
native_text = np.load(runs / "native-traced-tap/conditioning-0.npy").astype(np.float64)
per_row = np.linalg.norm(native_text - stock_text, axis=1) / np.linalg.norm(stock_text, axis=1)
out["conditioning"] = {
    "shape": list(native_text.shape), "bit_equal": bool(np.array_equal(native_text, stock_text)),
    "relative_rms": r(rel(native_text, stock_text)), "cosine": r(cosine(native_text, stock_text), 6),
    "norm_ratio": r(np.linalg.norm(native_text) / np.linalg.norm(stock_text)),
    "per_token_relative_rms": {"median": r(np.median(per_row)), "p95": r(np.percentile(per_row, 95)),
                               "max": r(per_row.max()), "argmax": int(per_row.argmax())},
}
if control:
    out["conditioning"]["injection"] = json.load(open(runs / "injection.json"))

# ---------------- sigmas, initial noise, steps
stock_sigmas = np.fromfile(runs / "stock-traced-trace/c0.sigmas.f32", dtype="<f4")
stock_x = [stock_state(f"x-{i:02d}") for i in range(STEPS)]
stock_den = [stock_state(f"denoised-{i:02d}") for i in range(STEPS)]
out["stock_solver_replay_max_relative_error"] = [
    r(replay_error(stock_x, stock_den, stock_sigmas, stock_return[w], w), 9) for w in (0, 1)]
out["stock_x_enter_equals_x_00"] = bool(np.array_equal(
    np.fromfile(runs / "stock-traced-trace/c0.x_enter.f32", dtype="<f4"),
    np.fromfile(runs / "stock-traced-trace/c0.x-00.f32", dtype="<f4")))
for run in natives:
    log = [json.loads(line) for line in open(runs / f"{run}-trace/steps.jsonl")]
    entries = [line for line in log if line["name"] == "x"]
    sigmas = np.array([line["sigma_bits"] for line in entries] + [entries[-1]["sigma_next_bits"]],
                      dtype=np.uint32).view(np.float32)
    x = [native_state(run, "x", i) for i in range(STEPS)]
    den = [native_state(run, "denoised", i) for i in range(STEPS)]
    end, returned = native_state(run, "x_end", STEPS), native_state(run, "x_return", STEPS)
    audio_scale = float((x[0][1] * stock_x[0][1]).sum() / (stock_x[0][1] ** 2).sum())
    side: dict = {
        "sigmas_bit_equal": bool(sigmas.size == stock_sigmas.size and np.array_equal(
            sigmas.view(np.uint32), stock_sigmas.view(np.uint32))),
        "sigmas_max_abs_difference": r(np.abs(sigmas.astype(np.float64) - stock_sigmas).max(), 9)
        if sigmas.size == stock_sigmas.size else None,
        "initial_noise": {
            "video_bit_equal": bool(np.array_equal(x[0][0].astype(np.float32), stock_x[0][0].astype(np.float32))),
            "video_values_differing": int((x[0][0].astype(np.float32) != stock_x[0][0].astype(np.float32)).sum()),
            "audio_scale_native_over_stock": r(audio_scale, 7),
            "audio_relative_after_scale": r(rel(x[0][1], audio_scale * stock_x[0][1]), 9),
        },
        "solver_replay_max_relative_error": [r(replay_error(x, den, sigmas, end[w], w), 9) for w in (0, 1)],
        "steps": [{
            "step": i, "sigma": r(stock_sigmas[i], 5),
            "state_video": r(rel(x[i][0], stock_x[i][0])),
            "prediction_video": r(rel(den[i][0], stock_den[i][0])),
            "state_audio": r(rel(x[i][1], audio_scale * stock_x[i][1])),
            "prediction_audio": r(rel(den[i][1], audio_scale * stock_den[i][1])),
        } for i in range(STEPS)],
        "end_state_video": r(rel(end[0], stock_return[0])),
        "end_state_audio": r(rel(end[1], audio_scale * stock_return[1])),
        "end_state_video_by_latent_frame": [r(rel(end[0][:, t], stock_return[0][:, t]), 3) for t in range(VIDEO[1])],
        "returned_latent_video": {
            "relative_rms": r(rel(returned[0], tap_video)), "cosine": r(cosine(returned[0], tap_video))},
        "returned_latent_audio": {
            "relative_rms": r(rel(returned[1], tap_audio)), "cosine": r(cosine(returned[1], tap_audio))},
    }
    first = side["steps"][0]
    side["step_0_prediction_by_latent_frame_video"] = [
        r(rel(den[0][0][:, t], stock_den[0][0][:, t]), 3) for t in range(VIDEO[1])]
    side["first_step_video_prediction_over_5_percent"] = next(
        (row["step"] for row in side["steps"] if row["prediction_video"] > 0.05), None)
    # ---------------- decoded opening and waveform
    ours = np.load(runs / f"{run}-tap/decoded_opening-0.npy").astype(np.float64)
    theirs = np.load(runs / "stock-traced-tap/decoded_opening-0.npy").astype(np.float64)
    luma = lambda frames: (frames * np.array([0.2126, 0.7152, 0.0722])).sum(-1).mean((1, 2))  # noqa: E731
    wave_ours = np.load(runs / f"{run}-tap/decoded_audio-0.npy").astype(np.float64).ravel()
    wave_theirs = np.load(runs / "stock-traced-tap/decoded_audio-0.npy").astype(np.float64).ravel()
    n = min(wave_ours.size, wave_theirs.size)
    side["decoded"] = {
        "opening_shape": [list(ours.shape), list(theirs.shape)],
        "opening_relative_rms": r(rel(ours, theirs)) if ours.shape == theirs.shape else None,
        "opening_mean_luma_native": [r(v, 3) for v in luma(ours)],
        "opening_mean_luma_stock": [r(v, 3) for v in luma(theirs)],
        "waveform_cosine_unaligned": r(cosine(wave_ours[:n], wave_theirs[:n]), 4),
    }
    out[run] = side

# ---------------- how steady the early predictions are, and what the text alone moves
frames = range(VIDEO[1])
out["stock_prediction_step_1_against_step_0_video"] = {
    "relative_rms": r(rel(stock_den[1][0], stock_den[0][0])),
    "by_latent_frame": [r(rel(stock_den[1][0][:, t], stock_den[0][0][:, t]), 3) for t in frames]}
if control:
    own, given = (native_state(run, "denoised", 0) for run in natives)
    out["native_step_0_prediction_own_text_against_stock_text"] = {
        "video": r(rel(own[0], given[0])), "audio": r(rel(own[1], given[1])),
        "video_by_latent_frame": [r(rel(own[0][:, t], given[0][:, t]), 3) for t in frames]}
json.dump(out, open(out_path, "w"), indent=1)
print("guards pass; written", out_path)
