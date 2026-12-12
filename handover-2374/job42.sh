#!/bin/bash
# SDXL: load without the whole blob (x41 against x39), and the floor at 1.5 GiB on both sides
cd /mnt/data2/agent-lanes/cuda-backend-neutral-20261210/dinkster-runtime
export WF=sdxl RUNS=1
SIDES=runtime LIB=../scratch/arena/lib_x39.so ../scratch/arena/run.sh pq_sdxl_whole_x39 whole --port 8299
SIDES=runtime LIB=../scratch/arena/lib_x41.so ../scratch/arena/run.sh pq_sdxl_whole whole --port 8299
export LIB=../scratch/arena/lib_x41.so
SIDES=runtime ../scratch/arena/run.sh pq_sdxl_3 3 --port 8299
SIDES=runtime ../scratch/arena/run.sh pq_sdxl_1.5 1.5 --port 8299
SIDES=comfy ../scratch/arena/run.sh pq_sdxl_1.5c 1.5 --port 8299
LEFT=3 ../scratch/job38.sh
../scratch/devtest_rw.sh
