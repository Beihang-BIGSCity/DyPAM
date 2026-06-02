#!/bin/bash
export OMP_NUM_THREADS=24

# Load common configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

MODEL=${2}
DATA_TYPE=${1}
EPOCH=${3}
BATCH_SIZE=16
# OUTPUT_DIR=$2
current_date=$(date +%d%H%M)

if [ "$OUTPUT_DIR" == "" ]; then
    OUTPUT_DIR="./results/${DATA_TYPE}/${MODEL}_${EPOCH}"
fi

if [[ -f "$OUTPUT_DIR/all_res.log" ]]; then
    echo "all_res.log already exists in $OUTPUT_DIR. Exiting."
    exit 0
fi

# Model checkpoint path - can be overridden by environment variable
if [ -n "$SAVED_PATH" ]; then
    SAVED_PATH="${SAVED_PATH}/${MODEL}"
else
    SAVED_PATH="${SAVED_PATH_BASE}/${MODEL}"
fi

args=()
args+=("--data_path" "$TEST_DATA_PATH")
args+=("--data_type" "${DATA_TYPE}")
args+=("--saved_path" "${SAVED_PATH}")
args+=("--epoch" "${EPOCH}")
args+=("--per_device_eval_batch_size" "${BATCH_SIZE}")

master_port=$((RANDOM % 5000 + 20000))
OUTPUT=$OUTPUT_DIR
mkdir -p $OUTPUT
accelerate launch --main_process_port $master_port \
    --use_deepspeed \
    --deepspeed_config_file script/ds_config_infer.json \
    eval.py \
    --all \
    --seed 1234 \
    --dtype bf16 \
    "${args[@]}" \
    --output_dir $OUTPUT 2> >(tee $OUTPUT/err.log >&2) | tee $OUTPUT/training.log 