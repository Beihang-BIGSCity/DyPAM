#!/bin/bash
# DyPAM base training script

# Load common configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"

# Base Args
DATA_TYPE=$1
SEQ_LEN=$2
MODEL_NAME=$3

# Train Args
ZERO_STAGE=$4
TRAIN_BATCH_SIZE=$5
GRAD_ACCU=$6
EVAL_BATCH_SIZE=$7
NUM_TRAIN_EPOCHS=$8
LEARNING_RATE=$9
WEIGHT_DECAY=${10}
WARMUP_RATIO=${11}

# DyPAM Args
EMBED_DIM=${12}
LORA_DIM=${13}
GATE_ALPHA=${14}

args=()

# Data path
if [[ "$DATA_TYPE" == "common" ]]; then
    args+=("--data_path" "./data/train/commonsense_15k.json")
elif [[ "$DATA_TYPE" == "math" ]]; then
    args+=("--data_path" "./data/train/math_10k.json")
else
    args+=("--data_path" $DATA_TYPE)
fi

# DyPAM flags
args+=("--dypam")
args+=("--embed_dim" "$EMBED_DIM")
args+=("--lora_dim" "$LORA_DIM")
if [ -n "$GATE_ALPHA" ]; then
    args+=("--gate_alpha" "$GATE_ALPHA")
fi

model_str="dypam_embed${EMBED_DIM}_lorar${LORA_DIM}"
if [ -n "$GATE_ALPHA" ]; then
    model_str="${model_str}_alpha${GATE_ALPHA}"
fi

# Head-wise bias: enabled by default unless NO_HEAD_WISE_BIAS=1
if [ -z "$NO_HEAD_WISE_BIAS" ]; then
    args+=("--head_wise_bias")
fi

args+=("--dtype" "bf16")
args+=("--max_seq_len" "$SEQ_LEN")

args+=("--model_name_or_path" "$BASE_PATH/$MODEL_NAME")
args+=("--per_device_train_batch_size" "$TRAIN_BATCH_SIZE")
args+=("--gradient_accumulation_steps" "$GRAD_ACCU")
args+=("--per_device_eval_batch_size" "$EVAL_BATCH_SIZE")
args+=("--num_train_epochs" "$NUM_TRAIN_EPOCHS")
args+=("--learning_rate" "$LEARNING_RATE")
args+=("--weight_decay" "$WEIGHT_DECAY")
args+=("--gradient_checkpointing")
args+=("--zero_stage" "$ZERO_STAGE")
args+=("--num_warmup_ratio" "$WARMUP_RATIO")

OUTPUT="${OUTPUT_FOLDER}/${DATA_TYPE}/${MODEL_NAME}_${model_str}_lr${LEARNING_RATE}"
mkdir -p $OUTPUT
echo $OUTPUT


INCLUDE_STR="localhost:$CUDA_VISIBLE_DEVICES"
unset CUDA_VISIBLE_DEVICES

master_port=$((RANDOM % 5000 + 20000))
deepspeed --include $INCLUDE_STR \
    --master_port $master_port ./finetune.py \
    --seed 2333 \
    --lr_scheduler_type cosine \
    --deepspeed \
    --val_set_size 300 \
    --eval_step 1000 \
    --eval_delay 0 \
    "${args[@]}" \
    --output_dir $OUTPUT 2> >(tee $OUTPUT/err.log >&2) | tee $OUTPUT/training.log
