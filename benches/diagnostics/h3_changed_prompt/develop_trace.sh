#!/usr/bin/env bash
# Plan or build the next generation of the isolated installation for the observed runs:
# the sources of ../tools/develop.sh with two replaced, the MiniMax pack source by the
# wrapper that carries the tap and the control, and the runtime wheel by the lane build
# with the step trace.
#   develop_trace.sh --plan
#   develop_trace.sh --approve sha256:DIGEST_FROM_PLAN --yes
# WHEELS names another folder that holds the one runtime wheel (default: wheels).
set -euo pipefail
F=$(cd "$(dirname "$0")" && pwd)
source "$F/../tools/environment.sh"
N=$R/dinkster-nodes/packages
packs=()
for name in models conditioning sampling latent utilities video image; do
  packs+=(--pack-source "$N/dinkster-nodes-$name")
done
dkenv develop --source "$R/Dinkster" --pack-source "$F/managed-minimax" "${packs[@]}" \
  --library-source "$N/dinkster-pack-helpers" \
  --library-source "$(ls "${WHEELS:-$F/wheels}"/dinkster_runtime-*.whl)" \
  --variant linux-nvidia --variants "$R/dk/variants.toml" --data "$R/dk/store" \
  --port "$DINKSTER_PORT" "$@"
