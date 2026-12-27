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

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export MODEL_NAME="${PROJECT_ROOT}/checkpoints/compiler_autotuning_qwen/${EXP_NAME}/global_step_${STEP}/actor/huggingface"

if [[ ! -d "$MODEL_NAME" ]]; then
    echo "Error: HF model dir not found: $MODEL_NAME"
    echo "Did you run: bash infer_model_merge.sh $DIM $STEP ?"
    exit 1
fi

if [[ ! -f "${MODEL_NAME}/model.safetensors" ]]; then
    echo "Error: model.safetensors missing in $MODEL_NAME (merge incomplete?)"
    exit 1
fi

echo "Serving: $MODEL_NAME"
echo "GPUs   : $CUDA_VISIBLE_DEVICES (tensor-parallel-size=2)"
echo "Port   : 8001"

vllm serve "$MODEL_NAME" \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --served-model-name agent \
    --port 8001 \
    --tensor-parallel-size 2
