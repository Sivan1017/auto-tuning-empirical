#!/bin/bash

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

PROJECT_ROOT="${PROJECT_ROOT:-/data/ningran/autotuning-size-techniques/Compiler-R1}"
PYTHON_SCRIPT="agent_r1.vllm_infer.chat_binsize"

DATA_DIR="${PROJECT_ROOT}/dataset/ll_input/"
LLVM_IR_DIR="/data/ningran/auto-tuning-dataset/ll_input/"
LLVM_TOOLS_PATH="${PROJECT_ROOT}/agent_r1/tool/tools/comiler_autotuning/raw_tool/"

OUTPUT_FILE="binsize_summary_ll_input.txt"

declare -a DATASETS=(
    "ll_input-cbench.parquet"
    "ll_input-polybench.parquet"
    "ll_input-others.parquet"
    "ll_input-cpu2017.parquet"
)

export LLVM_IR_DIR="$LLVM_IR_DIR"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

export no_proxy="localhost,127.0.0.1"
export NO_PROXY="localhost,127.0.0.1"

COMMON_ARGS=(
    --env optimizer
    --api-key EMPTY
    --api-base http://localhost:8001/v1
    --model agent
    --temperature 0.7
    --top-p 0.8
    --max-tokens 10240
    --repetition-penalty 1.05
    --llvm-ir-dir "$LLVM_IR_DIR"
    --llvm-tools-path "$LLVM_TOOLS_PATH"
)

printf "%-40s | %-22s | %-18s\n" "Dataset" "Avg text-size vs -Oz" "Success Rate (%)" > "$OUTPUT_FILE"
printf "%-40s-|-%-22s-|-%-18s\n" "----------------------------------------" "----------------------" "------------------" >> "$OUTPUT_FILE"

LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "$LOG_DIR"
RUN_STAMP=$(date +%Y%m%d_%H%M%S)

echo "Starting ll_input BINARY-SIZE batch evaluation..."
echo "LLVM_IR_DIR = $LLVM_IR_DIR"
echo "C sources   = /data/ningran/auto-tuning-dataset/{cBench,polyBench,others,cpu2017}"
echo "Per-source logs → ${LOG_DIR}/ll_input-*_binsize_${RUN_STAMP}.log"

for dataset_file in "${DATASETS[@]}"; do
    full_input_path="${DATA_DIR}${dataset_file}"
    source_tag="${dataset_file%.parquet}"
    log_file="${LOG_DIR}/${source_tag}_binsize_${RUN_STAMP}.log"
    per_record_dir="${LOG_DIR}/${source_tag}_binsize_${RUN_STAMP}_per_record"

    echo "====================================================="
    echo "Processing: ${dataset_file}"
    echo "Source log: ${log_file}"
    echo "====================================================="

    avg="N/A"
    exclude_count="N/A"
    attempted_count="N/A"
    success_rate="N/A"

    if [[ ! -f "$full_input_path" ]]; then
        echo "Error: Input file not found: ${full_input_path}"
        avg="File_Not_Found"
    else
        python3 -m "$PYTHON_SCRIPT" "${COMMON_ARGS[@]}" \
            --input-file "$full_input_path" \
            --per_record_log_dir "$per_record_dir" \
            --no-color 2>&1 | tee "$log_file"

        avg=$(grep -oP 'Average OverOz Score \(for included records\): \K[0-9.-]+' "$log_file" | tail -1)
        if [[ -z "$avg" ]]; then
            if grep -q "No valid scores were calculated" "$log_file"; then
                avg="No_Scores"
            elif grep -q "Error" "$log_file"; then
                avg="Error_Detected"
            else
                avg="N/A"
            fi
        fi

        exclude_count=$(grep -oP 'Records finally failed \(excluded from avg\): \K[0-9]+' "$log_file" | tail -1)
        attempted_count=$(grep -oP 'Total records attempted: \K[0-9]+' "$log_file" | tail -1)

        if [[ "$exclude_count" =~ ^[0-9]+$ && "$attempted_count" =~ ^[0-9]+$ ]]; then
            if [[ "$attempted_count" -gt 0 ]]; then
                success_rate=$(echo "scale=2; (($attempted_count - $exclude_count) * 100) / $attempted_count" | bc)
            fi
        fi

        echo ""
        echo ">> ${dataset_file}: Avg=${avg}  Attempted=${attempted_count}  Excluded=${exclude_count}  Rate=${success_rate}%"
    fi

    printf "%-40s | %-22s | %18s\n" "$dataset_file" "$avg" "${success_rate}%" >> "$OUTPUT_FILE"
done

echo ""
echo "====================================================="
echo "All sources done."
echo "  Summary table : ${OUTPUT_FILE}"
echo "  Source logs   : ${LOG_DIR}/ll_input-*_binsize_${RUN_STAMP}.log"
echo "  Per-record    : ${LOG_DIR}/ll_input-*_binsize_${RUN_STAMP}_per_record/"
echo "====================================================="
cat "$OUTPUT_FILE"
