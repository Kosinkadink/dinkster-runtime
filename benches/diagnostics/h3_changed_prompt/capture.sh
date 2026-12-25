#!/usr/bin/env bash
# The observed runs of the changed-prompt job (seed 1065), each the first job of a fresh
# server, once each under one exclusive tools/gpu-claim of GPU 1:
#   1. stock ComfyUI with the fidelity tap and the step trace armed;
#   2. Dinkster on the lane build (runtime 0abbbd4d plus the 41 observing lines of the
#      step trace, the tap and the unarmed control in the pack wrapper);
#   3. Dinkster again with the text encoder's output replaced by stock's recorded
#      conditioning rounded to BF16 (the control, fail closed).
# Sides 1 and 2 observe only: the MP4 of each must have the sha256 of the same job run
# with nothing added, and the capture stops otherwise. Side 3 runs only when the token
# ids of sides 1 and 2 are equal and their conditioning differs. Nothing is retried.
set -uo pipefail
F=$(cd "$(dirname "$0")" && pwd)
D=$F/runtime-trace/benches/diagnostics
RUNS=$F/runs
T=/tmp/dk-h3f-2374
PY=$F/../stock/venv/bin/python
STOCK_MP4=$(sha256sum "$RUNS"/stock-fresh/outputs/0/*.mp4 | cut -c1-64)
NATIVE_MP4=$(find "$RUNS/native-fresh/outputs" -name '*.mp4' -exec sha256sum {} + | cut -c1-64)
log=$RUNS/capture.log
[ -e "$log" ] || [ -e "$T" ] && { echo "already ran, or $T exists" >&2; exit 3; }
state() {
  date -u +%FT%TZ
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader
  free -m | sed -n 2,3p
}
{ echo "claimed CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"
  echo "expected stock $STOCK_MP4 native $NATIVE_MP4"; state; } >> "$log" 2>&1
side() {  # NAME SYSTEM EXPECTED_MP4_OR_EMPTY, with the side's environment already exported
  local name=$1 system=$2 expected=$3 rc got
  echo "$(date -u +%FT%TZ) start $name" >> "$log"
  "$F/run_changed_first.sh" "$system" "$name" > "$RUNS/$name.log" 2>&1
  rc=$?
  got=$(find "$RUNS/$name/outputs" -name '*.mp4' -exec sha256sum {} + 2>/dev/null | cut -c1-64 | tr '\n' ' ')
  { echo "$(date -u +%FT%TZ) end $name rc=$rc mp4 sha256=[$got]"; state; } >> "$log" 2>&1
  [ $rc -eq 0 ] || { echo "STOPPED at $name" >> "$log"; exit 7; }
  if [ -n "$expected" ] && [ "$got" != "$expected " ]; then
    echo "STOPPED at $name: output differs from the same job with nothing added" >> "$log"; exit 8
  fi
}
keep() {  # NAME: move what the worker wrote out of its temporary directory
  mkdir "$RUNS/$1-tap" "$RUNS/$1-trace"
  mv "$T"/lane-h3-tap/* "$RUNS/$1-tap/" && mv "$T"/lane-h3-trace/* "$RUNS/$1-trace/"
}

mkdir "$RUNS/stock-traced-tap" "$RUNS/stock-traced-trace"
( export LANE_H3_TAP_DIR=$RUNS/stock-traced-tap LANE_H3_TRACE_DIR=$RUNS/stock-traced-trace
  side stock-traced comfyui "$STOCK_MP4" ) || exit $?
sleep 30

mkdir "$T" "$T/lane-h3-trace"
( export TMPDIR=$T; side native-traced dinkster "$NATIVE_MP4" ) || exit $?
keep native-traced || { echo "STOPPED: the native side wrote no tap or trace" >> "$log"; exit 9; }
sleep 30

verdict=$("$PY" -B - "$RUNS" <<'P'
import json, sys
import numpy as np
runs = sys.argv[1]
stock = json.load(open(f"{runs}/stock-traced-tap/tokens-0.json"))["tokens"]
# Stock's token structure is {name: [[[id, weight], ...]]}; one of its rows must be the
# native ids.
rows = [[item[0] for item in batch] for batches in stock.values() if isinstance(batches, list)
        for batch in batches
        if isinstance(batch, list) and all(isinstance(item, list) and item and isinstance(item[0], int) for item in batch)]
native = np.load(f"{runs}/native-traced-tap/tokens-0.npy").tolist()
a = np.load(f"{runs}/stock-traced-tap/conditioning-0.npy")
b = np.load(f"{runs}/native-traced-tap/conditioning-0.npy")
if native not in rows:
    print("tokens-differ")
elif a.shape != (1, *b.shape):
    print("shapes-differ")
elif np.array_equal(a[0], b):
    print("conditioning-equal")
else:
    print("inject")
P
)
echo "$(date -u +%FT%TZ) tokens and conditioning: $verdict" >> "$log"
if [ "$verdict" != inject ]; then echo "$(date -u +%FT%TZ) DONE without the control" >> "$log"; exit 0; fi

mkdir "$T/lane-h3-inject" &&
  "$PY" -B "$D/h3_changed_prompt/make_injection.py" "$RUNS/stock-traced-tap/conditioning-0.npy" \
    "$RUNS/native-traced-tap/conditioning-0.npy" "$T/lane-h3-inject/conditioning.f32" \
    "$RUNS/injection.json" "$T/lane-h3-inject/expected.json" >> "$log" 2>&1 ||
  { echo "STOPPED: the injection could not be made" >> "$log"; exit 10; }
( export TMPDIR=$T; side native-control dinkster "" ) || { keep native-control; exit 7; }
keep native-control
cp "$T/lane-h3-inject/expected.json" "$RUNS/native-control-expected.json"
rm -r "$T"
echo "$(date -u +%FT%TZ) DONE" >> "$log"
