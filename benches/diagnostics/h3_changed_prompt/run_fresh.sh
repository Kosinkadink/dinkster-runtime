#!/usr/bin/env bash
# The changed-prompt job (seed 1065) as the first job of a fresh server, once on each
# system, with nothing added to either: Dinkster first, then stock ComfyUI. Run once
# under one exclusive tools/gpu-claim of GPU 1. Stops at the first nonzero exit.
set -uo pipefail
F=$(cd "$(dirname "$0")" && pwd)
log=$F/runs/fresh.log
mkdir -p "$F/runs"
[ -e "$log" ] && { echo "already ran" >&2; exit 3; }
state() {
  date -u +%FT%TZ
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader
  free -m | sed -n 2,3p
}
{ echo "claimed CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"; state; } >> "$log" 2>&1
for pair in "dinkster native-fresh" "comfyui stock-fresh"; do
  set -- $pair
  echo "$(date -u +%FT%TZ) start $2" >> "$log"
  "$F/run_changed_first.sh" "$1" "$2" > "$F/runs/$2.log" 2>&1
  rc=$?
  { echo "$(date -u +%FT%TZ) end $2 rc=$rc"; find "$F/runs/$2/outputs" -name '*.mp4' -exec sha256sum {} +; state; } >> "$log" 2>&1
  [ $rc -eq 0 ] || { echo "STOPPED at $2" >> "$log"; exit $rc; }
  sleep 30
done
echo "$(date -u +%FT%TZ) DONE" >> "$log"
