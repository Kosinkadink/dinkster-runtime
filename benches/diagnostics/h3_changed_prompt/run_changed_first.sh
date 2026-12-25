#!/usr/bin/env bash
# One fresh server and one job: the series' changed-prompt job (seed 1065) submitted
# first. Otherwise run.sh's arguments. Run it under tools/gpu-claim on GPU 1 alone.
#   run_changed_first.sh dinkster|comfyui OUTPUT_NAME [--offline-check]
# Extra environment (the tap variables of the stock side) reaches the server unchanged.
set -euo pipefail
source "$(dirname "$0")/../tools/environment.sh"
EVIDENCE=$R/fidelity/runs
INPUTS=$R/fidelity/inputs
if [ "${3:-}" = --offline-check ]; then
  export CUDA_VISIBLE_DEVICES=
else
  [ $# -eq 2 ] || { echo "usage: run_changed_first.sh dinkster|comfyui OUTPUT_NAME [--offline-check]" >&2; exit 2; }
  [ "${CUDA_VISIBLE_DEVICES:-}" = "$GPU_UUID" ] || { echo "refusing: claim is '${CUDA_VISIBLE_DEVICES:-}', expected GPU 1 alone" >&2; exit 3; }
fi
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
mkdir -p "$EVIDENCE"
cd "$R/harness"
exec env -u PYTHONPATH -u VIRTUAL_ENV HOME="$R/dk/home" DINKSTER_HOME="$R/dk/home/.dinkster" \
  DINKSTER_ACCELERATOR=auto \
  "$python" -B -m tools.workflow_benchmark "$system" \
  --workflow "$INPUTS/workflow.json" --workflow-provenance "$INPUTS/provenance.json" \
  --artifacts "$INPUTS/artifacts.json" --repo "$R/Dinkster" \
  --reference-root "$STOCK" --reference-commit "$STOCK_COMMIT" \
  --seed-input noise.noise_seed --seed 1065 --warm-runs 0 \
  --step-progress sampler=20 --gpu-uuid "$GPU_UUID" --sampled-memory-only \
  --startup-timeout 900 --job-timeout 900 \
  --port "$port" "${side[@]}" --output "$EVIDENCE/$name" "${@:3}"
