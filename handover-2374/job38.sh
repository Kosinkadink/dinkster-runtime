#!/bin/bash
# fidelity of the SDXL UNet, weights resident and streamed
cd /mnt/data2/agent-lanes/cuda-backend-neutral-20261210/dinkster-runtime
export CUDA_VISIBLE_DEVICES=GPU-66e690fe-c321-d3f3-5192-17a757c711f5
LIB=${LIB:-../scratch/arena/lib_x41.so}
fid() { ../venv/bin/python benches/comfy_server/fidelity.py --comfy-dir ../ComfyUI --models-dir /home/kosin/Dinkster/Models --workflow benches/comfy_server/workflows/sdxl.json --reference juggernautXL_v9Rdphoto2Lightning.safetensors --ffi-lib $LIB --port 8299 --set sampler.steps=${STEPS:-4} --out ../scratch/arena/$1.json 2>&1 | tail -4 | cut -c1-300; }
fid fid_sdxl_whole
sleep infinity | ../venv/bin/python benches/comfy_server/ballast.py $((${LEFT:-4}<<30)) > ../scratch/ballast.out &
for i in $(seq 1 60); do grep -q ready ../scratch/ballast.out && break; sleep 0.5; done
fid fid_sdxl_${LEFT:-4}
kill $(jobs -p) 2>/dev/null
pkill -P $$ sleep 2>/dev/null
wait 2>/dev/null
