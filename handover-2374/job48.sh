#!/bin/bash
cd /mnt/data2/agent-lanes/cuda-backend-neutral-20261210/dinkster-runtime
export RUNS=1 SIDES=runtime LIB=../scratch/arena/lib_x43.so DK_WEIGHT_FILE_DIR=/mnt/data2/agent-lanes/cuda-backend-neutral-20261210/scratch/wfile
WF=ltx25_distilled ../scratch/arena/run.sh hg_ltx_15 15 --port 8299
WF=minimax_h3 ../scratch/arena/run.sh hg_h3_15 15 --port 8299
