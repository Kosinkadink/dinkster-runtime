#!/usr/bin/env bash
# One invocation of the comparison: a fresh server, the cold job and the changed-prompt
# job. Run it under tools/gpu-claim on GPU 1 alone; the installation must be stopped.
#   run.sh dinkster|comfyui OUTPUT_NAME [--offline-check]
# With --offline-check the harness validates the route's inputs and starts nothing; that
# needs no claim and runs with every GPU hidden.
# The arguments are those of the retained X570 series (cmp5/run.sh) with this host's
# paths and device.
set -euo pipefail
source "$(dirname "$0")/environment.sh"
if [ "${3:-}" = --offline-check ]; then
  export CUDA_VISIBLE_DEVICES=
else
  [ $# -eq 2 ] || { echo "usage: run.sh dinkster|comfyui OUTPUT_NAME [--offline-check]" >&2; exit 2; }
fi
[ "${3:-}" = --offline-check ] || [ "${CUDA_VISIBLE_DEVICES:-}" = "$GPU_UUID" ] || { echo "refusing: claim is '${CUDA_VISIBLE_DEVICES:-}', expected GPU 1 alone" >&2; exit 3; }
system=$1; name=$2
python=$INSTALLATION/builds/$(cat "$INSTALLATION/current")/python/bin/python3
if [ "$system" = dinkster ]; then
  port=$DINKSTER_PORT
  side=(--native-jobs "$INPUTS/native-jobs.json" --installation "$INSTALLATION"
    --supervisor-python "$R/Dinkster/.run/bootstrap/bin/python3" --isolated-root "$R/dk")
else
  port=$STOCK_PORT
  side=(--server-python "$R/stock/venv/bin/python")
fi
cd "$R/harness"
exec env -u PYTHONPATH -u VIRTUAL_ENV HOME="$R/dk/home" DINKSTER_HOME="$R/dk/home/.dinkster" \
  DINKSTER_ACCELERATOR=auto \
  "$python" -B -m tools.workflow_benchmark "$system" \
  --workflow "$INPUTS/workflow.json" --workflow-provenance "$INPUTS/provenance.json" \
  --artifacts "$INPUTS/artifacts.json" --repo "$R/Dinkster" \
  --reference-root "$STOCK" --reference-commit "$STOCK_COMMIT" \
  --seed-input noise.noise_seed --seed 1064 --changed-text "$INPUTS/changed-text.json" --warm-runs 1 \
  --step-progress sampler=20 --gpu-uuid "$GPU_UUID" --sampled-memory-only \
  --startup-timeout 900 --job-timeout 900 \
  --port "$port" "${side[@]}" --output "$EVIDENCE/$name" "${@:3}"
