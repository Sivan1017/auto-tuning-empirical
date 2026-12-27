#!/bin/bash
set -u

DIM="${1:-size}"
STEP="${2:-40}"

PROJECT_ROOT="${PROJECT_ROOT:-/data/ningran/autotuning-size-techniques/Compiler-R1}"

case "$DIM" in
    size)
        EXP_NAME="grpo-after-sft-Qwen2.5-7B-Instruct"
        ;;
    time)
        EXP_NAME="grpo-time-Qwen2.5-7B-Instruct"
        ;;
    *)
        echo "Usage: $0 [size|time] [step]"
        echo "  unknown dimension: $DIM"
        exit 1
        ;;
esac

export CHECKPOINT_DIR="${PROJECT_ROOT}/checkpoints/compiler_autotuning_qwen/${EXP_NAME}/global_step_${STEP}/actor/"

if [[ ! -d "$CHECKPOINT_DIR" ]]; then
    echo "Error: Checkpoint dir not found: $CHECKPOINT_DIR"
    exit 1
fi

echo "Merging: $CHECKPOINT_DIR"
python3 verl/scripts/model_merger.py --local_dir "$CHECKPOINT_DIR"
echo "Done. HF model at: ${CHECKPOINT_DIR}huggingface/"
