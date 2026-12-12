#!/bin/bash
cd /mnt/data2/agent-lanes/cuda-backend-neutral-20261210/dinkster-runtime
. ../env.sh
CARGO_TARGET_DIR=target-cuda13 nice -n 19 cargo test -j 8 -p dinkster-nn --features cuda --lib -- blocks_read_back idle_weights 2>&1 | grep -E "^test |test result|^error|FAILED|panicked|assert|^warning: unused" -A6
