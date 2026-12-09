#!/usr/bin/env bash
# Bound CUDA compiler memory on hosted runners without reducing fatbin targets.
set -euo pipefail

# Cargo's job limit does not cover the build script's per-source nvcc threads.
exec 9>"${TMPDIR:-/tmp}/dinkster-nvcc.lock"
flock 9
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-} --threads 1"
exec ccache "$@"
