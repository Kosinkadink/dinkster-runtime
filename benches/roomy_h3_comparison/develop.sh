#!/usr/bin/env bash
# Plan or build the isolated development installation that runs MiniMax-H3 natively: the
# engine checkout, the managed MiniMax pack source, the packs the workload's nodes come
# from, the helper library and the runtime wheel.
#   develop.sh --plan
#   develop.sh --approve sha256:DIGEST_FROM_PLAN --yes
# The build starts the engine; stop it (dkenv stop --yes) before measuring.
set -euo pipefail
source "$(dirname "$0")/environment.sh"
N=$R/dinkster-nodes/packages
packs=()
for name in models conditioning sampling latent utilities video image; do
  packs+=(--pack-source "$N/dinkster-nodes-$name")
done
dkenv develop --source "$R/Dinkster" --pack-source "$R/managed/minimax" "${packs[@]}" \
  --library-source "$N/dinkster-pack-helpers" \
  --library-source "$(ls "$R"/wheels/dinkster_runtime-*.whl)" \
  --variant linux-nvidia --variants "$R/dk/variants.toml" --data "$R/dk/store" \
  --port "$DINKSTER_PORT" "$@"
