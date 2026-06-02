#!/bin/bash
# Common configuration for DyPAM project
# Source this file at the beginning of other scripts

export KMP_DUPLICATE_LIB_OK=TRUE

# ========== Path Configuration ==========
# Override these via environment variables if needed

# Model library path (where pretrained models are stored)
if [ -z "$BASE_PATH" ]; then
    BASE_PATH="/path/to/models"
fi

# Training output folder
if [ -z "$OUTPUT_FOLDER" ]; then
    OUTPUT_FOLDER="./outs"
fi

# Saved model path for evaluation
if [ -z "$SAVED_PATH_BASE" ]; then
    SAVED_PATH_BASE="./outs"
fi

# Data paths
TRAIN_DATA_PATH="./data/train"
TEST_DATA_PATH="./data/test"

# ========== Export variables ==========
export BASE_PATH
export OUTPUT_FOLDER
export SAVED_PATH_BASE
export TRAIN_DATA_PATH
export TEST_DATA_PATH
