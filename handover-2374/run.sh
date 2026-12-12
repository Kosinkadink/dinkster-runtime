#!/bin/bash
# usage: run.sh <tag> <left-gib|whole> [extra client args]; env vars pass to the server
cd /mnt/data2/agent-lanes/cuda-backend-neutral-20261210/dinkster-runtime
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-GPU-66e690fe-c321-d3f3-5192-17a757c711f5}
tag=$1; left=$2; shift 2
L=""; [ "$left" != whole ] && L="--left-gib $left"
../venv/bin/python benches/comfy_server/client.py --comfy-dir ../ComfyUI --models-dir /home/kosin/Dinkster/Models --workflow benches/comfy_server/workflows/${WF:-flux1_dev}.json --ffi-lib ${LIB:-target-arena/release/libdinkster_ffi.so} $L --sides ${SIDES:-runtime} --runs ${RUNS:-1} "$@" --out ../scratch/arena/$tag.json 2>&1 | grep "steady step median\|FAIL\|rror" | sed "s/^/$tag: /"
