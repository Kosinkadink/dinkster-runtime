#!/usr/bin/env bash
# Three matched pairs, the systems strictly alternating, ComfyUI first: stock-N then
# dinkster-N, each a fresh server with the cold job and the changed-prompt job. Run it
# once under one exclusive tools/gpu-claim of GPU 1 with nothing else timing on the host.
# It stops at the first invocation that does not exit 0; nothing is retried.
set -uo pipefail
source "$(dirname "$0")/environment.sh"
state() {
  date -u +%FT%TZ
  nvidia-smi --query-gpu=index,uuid,memory.used,temperature.gpu,power.draw --format=csv,noheader
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
  free -m | sed -n 2,3p
  grep -E "pswpin|pswpout" /proc/vmstat
  cat /proc/loadavg
}
log=$EVIDENCE/series.log
mkdir -p "$EVIDENCE"
[ -e "$log" ] && { echo "series already ran" >&2; exit 3; }
{ echo "claimed CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"; state; } >> "$log" 2>&1
for pair in 1 2 3; do
  for system in comfyui dinkster; do
    name=$([ $system = comfyui ] && echo stock || echo dinkster)-$pair
    echo "$(date -u +%FT%TZ) start $name" >> "$log"
    "$R/tools/run.sh" $system $name > "$EVIDENCE/$name.log" 2>&1
    rc=$?
    { echo "$(date -u +%FT%TZ) end $name rc=$rc"; state; } >> "$log" 2>&1
    if [ $rc -ne 0 ]; then echo "SERIES STOPPED at $name" >> "$log"; exit $rc; fi
    # The engine's port stays bound for a while after its supervisor stops it.
    sleep 60
  done
done
echo "$(date -u +%FT%TZ) SERIES DONE" >> "$log"
