#!/usr/bin/env bash
# The block window matrix of one model, one case per process, on two visible GPUs:
#
#   BIN=target/release/examples/block_window_two_gpus MODELS=<models> CONDITIONING=<dir> \
#     benches/block_window/matrix.sh <out dir> <minimax|flux> <limit> <reserve> <small> <large> <cfg> <adapter> [label ...]
#
# <limit> is the GiB each device may use and <reserve> what it keeps beside its blocks;
# <small> and <large> are an uneven pair of limits. HOOKS_GIB is added to the limit and to
# the reserve of the rows with adapter hooks, whose factors every device holds beside its
# blocks. With labels, only those rows run.
set -uo pipefail
out=$1; model=$2; L=$3; R=$4; lo=$5; hi=$6; G=$7; lora=$8; shift 8
only=" $* "
calc() { python3 -c "print($1)"; }
twice=$(calc "$L*2"); roomy=$(calc "$L+2")
HL=$(calc "$L+${HOOKS_GIB:-0}"); HR=$(calc "$R+${HOOKS_GIB:-0}")
mkdir -p "$out"
run() {
  local label=$1; shift
  if [ "$only" != "  " ] && [[ "$only" != *" $label "* ]]; then return; fi
  echo "== $model $label: $*"
  "$BIN" --model "$model" --label "$label" --models "$MODELS" --conditioning "$CONDITIONING" \
    --out "$out" "$@" 2> "$out/$label.stderr" | cut -c1-200
  local status=${PIPESTATUS[0]}
  echo "== $label exit $status"
  [ "$status" -eq 0 ] || tail -5 "$out/$label.stderr"
}
run reference --case one
run aggregate --case one --limits $twice --reference reference
run streaming --case one --limits $L --reference reference
run pipeline --case pipeline --limits $L,$L --reserve $R --reference reference
run pipeline_host --case pipeline --limits $L,$L --reserve $R --link host --reference reference
run pipeline_small_first --case pipeline --limits $lo,$hi --reserve $R --reference reference
run pipeline_small_last --case pipeline --limits $hi,$lo --reserve $R --reference reference
run moving --case moving --limits $L,$roomy --reserve $R --reference reference
run moving_host --case moving --limits $L,$roomy --reserve $R --link host --reference reference
run refusal --case refusal --limits $L,$L --reserve $R --reference reference
run controls --case controls --limits $L,$L --reserve $R
run reference_hooks --case one --lora "$lora"
run streaming_hooks --case one --limits $HL --lora "$lora" --reference reference_hooks
run pipeline_hooks --case pipeline --limits $HL,$HL --reserve $HR --lora "$lora" --reference reference_hooks
run pipeline_hooks_host --case pipeline --limits $HL,$HL --reserve $HR --link host --lora "$lora" --reference reference_hooks
run reference_cfg --case one --cfg $G
run streaming_cfg --case one --limits $L --cfg $G --reference reference_cfg
run pipeline_cfg --case pipeline --limits $L,$L --reserve $R --cfg $G --reference reference_cfg
run pipeline_cfg_host --case pipeline --limits $L,$L --reserve $R --link host --cfg $G --reference reference_cfg
run overlapped_cfg --case overlapped --limits $L,$L --reserve $R --cfg $G --reference reference_cfg
run overlapped_cfg_host --case overlapped --limits $L,$L --reserve $R --link host --cfg $G --reference reference_cfg
run guidance_cfg --case guidance --limits $L,$L --cfg $G --reference reference_cfg
run guidance_cfg_roomy --case guidance --cfg $G --reference reference_cfg
if [ "$model" = minimax ]; then
  run ring --case ring --limits $L,$L --reference reference
  run ring_roomy --case ring --reference reference
  run ring_fp8 --case ring_fp8 --limits $L,$L --reference reference
  run ring_fp8_roomy --case ring_fp8 --reference reference
fi
