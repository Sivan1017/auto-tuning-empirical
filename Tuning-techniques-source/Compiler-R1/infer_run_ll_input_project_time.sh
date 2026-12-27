#!/bin/bash
set -u

PROJECT_ROOT="${PROJECT_ROOT:-/data/ningran/autotuning-size-techniques/Compiler-R1}"
DATA_DIR="${PROJECT_ROOT}/dataset/ll_input"
LLVM_IR_DIR="/data/ningran/auto-tuning-dataset/ll_input"
LLVM_TOOLS_PATH="${PROJECT_ROOT}/agent_r1/tool/tools/comiler_autotuning/raw_tool"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${PROJECT_ROOT}/logs/project_time_${RUN_STAMP}"
SUMMARY="${PROJECT_ROOT}/project_time_summary_ll_input.txt"

export PROJECT_ROOT LLVM_IR_DIR
export no_proxy="localhost,127.0.0.1"
export NO_PROXY="localhost,127.0.0.1"
export TIME_GA_MAX_WORKERS="${TIME_GA_MAX_WORKERS:-64}"
mkdir -p "$LOG_DIR"

datasets=(
  ll_input-cbench.parquet
  ll_input-cpu2017.parquet
  ll_input-polybench.parquet
  ll_input-others.parquet
)

printf "%-30s | %-14s | %-10s\n" Dataset Avg-vs-O3 Success > "$SUMMARY"
for dataset_file in "${datasets[@]}"; do
  input="${DATA_DIR}/${dataset_file}"
  tag="${dataset_file%.parquet}"
  log="${LOG_DIR}/${tag}.log"
  records="${LOG_DIR}/${tag}_per_record"
  audits="${LOG_DIR}/${tag}_audit"
  python3 -m agent_r1.vllm_infer.chat \
    --env optimizer \
    --api-key EMPTY \
    --api-base http://localhost:8001/v1 \
    --model agent \
    --temperature 0.7 \
    --top-p 0.8 \
    --max-tokens 4096 \
    --repetition-penalty 1.10 \
    --llvm-ir-dir "$LLVM_IR_DIR" \
    --llvm-tools-path "$LLVM_TOOLS_PATH" \
    --metric_type time \
    --project-time-final \
    --project-time-warmups "${PROJECT_TIME_WARMUPS:-1}" \
    --project-time-runs "${PROJECT_TIME_RUNS:-5}" \
    --project-time-timeout "${PROJECT_TIME_TIMEOUT:-3600}" \
    --project-audit-dir "$audits" \
    --input-file "$input" \
    --per_record_log_dir "$records" \
    --no-color 2>&1 | tee "$log"

  avg="$(grep -oP 'Average OverOz Score \(for included records\): \K[0-9.-]+' "$log" | tail -1)"
  attempted="$(grep -oP 'Total records attempted: \K[0-9]+' "$log" | tail -1)"
  failed="$(grep -oP 'Records finally failed \(excluded from avg\): \K[0-9]+' "$log" | tail -1)"
  success="N/A"
  if [[ "$attempted" =~ ^[0-9]+$ && "$failed" =~ ^[0-9]+$ && "$attempted" -gt 0 ]]; then
    success="$(awk -v a="$attempted" -v f="$failed" 'BEGIN { printf "%.2f%%", (a-f)*100/a }')"
  fi
  printf "%-30s | %-14s | %-10s\n" "$tag" "${avg:-N/A}" "$success" >> "$SUMMARY"
done

cat "$SUMMARY"
echo "Logs and audit JSON: $LOG_DIR"
