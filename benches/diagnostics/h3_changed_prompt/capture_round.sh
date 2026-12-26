#!/usr/bin/env bash
# The rounded-weight runs of the changed-prompt job (seed 1065), each the first job of a
# fresh server, once each under one exclusive tools/gpu-claim of GPU 1. Both are the
# control of capture.sh (stock's recorded conditioning rounded to BF16 in place of the
# text encoder's output, fail closed) on the lane build that also carries the rounding
# switch of crates/dinkster-safetensors:
#   1. the switch not armed: the MP4 must have the sha256 of capture.sh's control, which
#      shows the build changes nothing by itself, and the capture stops otherwise;
#   2. the switch armed: the checkpoint's float32 time embedder, patch projections and
#      output heads, weights and biases, are read rounded to BF16 (the rounding of the
#      seed 1064 diagnosis);
#   3. the switch armed for weights only: the biases stay as stored. By source, stock
#      ComfyUI casts these weights to BF16 on load and, loading with assign under dynamic
#      VRAM, may keep the biases as stored; the two armed runs bracket that.
# Nothing is retried.
set -uo pipefail
F=$(cd "$(dirname "$0")" && pwd)
D=$F/runtime-trace/benches/diagnostics
RUNS=$F/runs
T=/tmp/dk-h3f-2374
PY=$F/../stock/venv/bin/python
CONTROL_MP4=$(find "$RUNS/native-control/outputs" -name '*.mp4' -exec sha256sum {} + | cut -c1-64)
log=$RUNS/capture-round.log
[ -e "$log" ] || [ -e "$T" ] && { echo "already ran, or $T exists" >&2; exit 3; }
state() {
  date -u +%FT%TZ
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader
  free -m | sed -n 2,3p
}
{ echo "claimed CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"
  echo "expected control $CONTROL_MP4"; state; } >> "$log" 2>&1
side() {  # NAME EXPECTED_MP4_OR_EMPTY
  local name=$1 expected=$2 rc got
  echo "$(date -u +%FT%TZ) start $name" >> "$log"
  TMPDIR=$T "$F/run_changed_first.sh" dinkster "$name" > "$RUNS/$name.log" 2>&1
  rc=$?
  got=$(find "$RUNS/$name/outputs" -name '*.mp4' -exec sha256sum {} + 2>/dev/null | cut -c1-64 | tr '\n' ' ')
  { echo "$(date -u +%FT%TZ) end $name rc=$rc mp4 sha256=[$got]"; state; } >> "$log" 2>&1
  mkdir "$RUNS/$name-tap" "$RUNS/$name-trace"
  mv "$T"/lane-h3-tap/* "$RUNS/$name-tap/"; mv "$T"/lane-h3-trace/* "$RUNS/$name-trace/"
  [ $rc -eq 0 ] || { echo "STOPPED at $name" >> "$log"; exit 7; }
  if [ -n "$expected" ] && [ "$got" != "$expected " ]; then
    echo "STOPPED at $name: output differs from the control without the switch" >> "$log"; exit 8
  fi
}

mkdir "$T" "$T/lane-h3-trace" "$T/lane-h3-inject" &&
  "$PY" -B "$D/h3_changed_prompt/make_injection.py" "$RUNS/stock-traced-tap/conditioning-0.npy" \
    "$RUNS/native-traced-tap/conditioning-0.npy" "$T/lane-h3-inject/conditioning.f32" \
    "$RUNS/injection-round.json" "$T/lane-h3-inject/expected.json" > /dev/null 2>> "$log" &&
  cmp "$T/lane-h3-inject/expected.json" "$RUNS/native-control-expected.json" >> "$log" 2>&1 ||
  { echo "STOPPED: the injection could not be made as before" >> "$log"; exit 10; }

side native-control-repeat "$CONTROL_MP4"
sleep 30

mkdir "$T/lane-h3-bf16-island"
side native-control-round ""
mv "$T/lane-h3-bf16-island/rounded.jsonl" "$RUNS/native-control-round-rounded.jsonl" ||
  { echo "STOPPED: the armed run rounded nothing" >> "$log"; exit 9; }
sleep 30

touch "$T/lane-h3-bf16-island/weights-only"
side native-control-round-weights ""
mv "$T/lane-h3-bf16-island/rounded.jsonl" "$RUNS/native-control-round-weights-rounded.jsonl" ||
  { echo "STOPPED: the weights-only run rounded nothing" >> "$log"; exit 9; }
rm -r "$T"
echo "$(date -u +%FT%TZ) DONE" >> "$log"
