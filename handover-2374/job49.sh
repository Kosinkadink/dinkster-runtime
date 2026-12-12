#!/bin/bash
cd /mnt/data2/agent-lanes/cuda-backend-neutral-20261210/dinkster-runtime
export RUNS=1 SIDES=runtime LIB=../scratch/arena/lib_x44.so DK_WEIGHT_FILE_DIR=/mnt/data2/agent-lanes/cuda-backend-neutral-20261210/scratch/wcache
WF=ltx25_distilled ../scratch/arena/run.sh hc_ltx_15_a 15 --port 8299
ls -la $DK_WEIGHT_FILE_DIR
WF=ltx25_distilled ../scratch/arena/run.sh hc_ltx_15_b 15 --port 8299
WF=sdxl ../scratch/arena/run.sh hc_sdxl_3_a 3 --port 8299
WF=sdxl ../scratch/arena/run.sh hc_sdxl_3_b 3 --port 8299
ls -la $DK_WEIGHT_FILE_DIR
