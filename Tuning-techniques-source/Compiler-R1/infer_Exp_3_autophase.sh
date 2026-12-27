#!/bin/bash
set -e


export CUDA_VISIBLE_DEVICES=0,1

PROJECT_ROOT="${PROJECT_ROOT:-/data/ningran/autotuning-size-techniques/Compiler-R1}"
SFT_MODEL_PARENT_DIR=""./model_save/pure_autophase_Exp3/""
MODEL_CHECKPOINT_PATH=" "
TEST_BASE_DIR="${PROJECT_ROOT}/examples/data_preprocess/llvmir_datasets/after_cleaned_test/"
RAW_TOOL_PATH="${PROJECT_ROOT}/agent_r1/tool/tools/comiler_autotuning/raw_tool/"
PYTHON_SCRIPT_NAME="evaluate_sft_batch_autophase.py"

DATASETS_TO_TEST=( "cbench-v1" "blas-v0" "mibench-v1" "chstone-v0" "tensorflow-v0" "npb-v0" "opencv-v0" )
NUM_ANSWERS_LIST=(1)
BASE_MODEL_NAME="Qwen/Qwen2.5-3B-Instruct"
NUM_WORKERS=16

OUTPUT_TABLE_FILE="batch_evaluation_results_mp.txt"
OUTPUT_PLOT_FILE="batch_evaluation_plot_mp.png"



if [ -z "$MODEL_CHECKPOINT_PATH" ]; then
    echo "Searching for latest 'global_step_*' checkpoint in $SFT_MODEL_PARENT_DIR..."
    latest_checkpoint=$(ls -d "$SFT_MODEL_PARENT_DIR"/global_step_* 2>/dev/null | sort -V | tail -n 1)
    if [ -z "$latest_checkpoint" ] || [ ! -d "$latest_checkpoint" ]; then
        echo "Error: No 'global_step_*' checkpoint directory found in $SFT_MODEL_PARENT_DIR!"
        exit 1
    fi
    MODEL_CHECKPOINT_PATH="$latest_checkpoint"
    echo "Automatically found latest checkpoint: $MODEL_CHECKPOINT_PATH"
else
    echo "Using specified checkpoint path: $MODEL_CHECKPOINT_PATH"
    if [ ! -e "$MODEL_CHECKPOINT_PATH" ]; then
       echo "Error: Specified checkpoint path does not exist: $MODEL_CHECKPOINT_PATH"
       exit 1
    fi
fi

if [ ! -d "$RAW_TOOL_PATH" ]; then
    echo "Error: Raw tool path does not exist: $RAW_TOOL_PATH"
    exit 1
fi
if [ ! -f "$PYTHON_SCRIPT_NAME" ]; then
    echo "Error: Python script not found: $PYTHON_SCRIPT_NAME"
    exit 1
fi
echo "All path checks passed."

datasets_arg="${DATASETS_TO_TEST[*]}"
num_answers_arg="${NUM_ANSWERS_LIST[*]}"

echo "========================================"
echo "Starting SFT model batch evaluation script (multiprocessing)..."
echo "Model checkpoint: $MODEL_CHECKPOINT_PATH"
echo "Test base directory: $TEST_BASE_DIR"
echo "Test datasets: $datasets_arg"
echo "Number of test answers: $num_answers_arg"
echo "Raw Tool path: $RAW_TOOL_PATH"
echo "Base model (backup): $BASE_MODEL_NAME"
echo "Visible GPUs: $CUDA_VISIBLE_DEVICES"
echo "Number of workers: $NUM_WORKERS"
echo "Output table: $OUTPUT_TABLE_FILE"
echo "Output plot: $OUTPUT_PLOT_FILE"
echo "========================================"

python3 "$PYTHON_SCRIPT_NAME" \
    --model_path "$MODEL_CHECKPOINT_PATH" \
    --test_base_dir "$TEST_BASE_DIR" \
    --raw_tool_path "$RAW_TOOL_PATH" \
    --datasets "$TEST_BASE_DIR" \
    --num_answers_list $num_answers_arg \
    --base_model "$BASE_MODEL_NAME" \
    --output_table "$OUTPUT_TABLE_FILE" \
    --output_plot "$OUTPUT_PLOT_FILE" \
    --num_workers "$NUM_WORKERS"

PYTHON_EXIT_CODE=$?

if [ $PYTHON_EXIT_CODE -eq 0 ]; then
    echo "========================================"
    echo "Batch evaluation script completed successfully."
    echo "Results table saved to: $OUTPUT_TABLE_FILE"
    echo "Results plot saved to: $OUTPUT_PLOT_FILE"
    echo "========================================"
else
    echo "========================================"
    echo "Error: Batch evaluation script failed with exit code: $PYTHON_EXIT_CODE"
    echo "========================================"
    exit $PYTHON_EXIT_CODE
fi

exit 0
