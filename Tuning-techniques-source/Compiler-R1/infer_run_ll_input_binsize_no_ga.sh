#!/bin/bash
set -u
set -o pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/data/ningran/autotuning-size-techniques/Compiler-R1}"
PYTHON="${PYTHON:-/data/ningran/anaconda3/envs/Compiler-R1/bin/python}"
DATA_DIR="${PROJECT_ROOT}/dataset/ll_input_size"
LLVM_IR_DIR="/data/ningran/auto-tuning-dataset/ll_input"
LLVM_TOOLS_PATH="${PROJECT_ROOT}/agent_r1/tool/tools/comiler_autotuning/raw_tool"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${PROJECT_ROOT}/logs/binsize_no_ga_${RUN_STAMP}"
API_BASE="${API_BASE:-http://localhost:8002/v1}"
RESULT_JSONL="${RUN_DIR}/all_records.jsonl"
BETTER_JSONL="${RUN_DIR}/better_than_oz.jsonl"

export PROJECT_ROOT LLVM_IR_DIR
export no_proxy="localhost,127.0.0.1"
export NO_PROXY="localhost,127.0.0.1"
mkdir -p "$RUN_DIR"

datasets=(
  ll_input-cbench.parquet
  ll_input-polybench.parquet
  ll_input-others.parquet
  ll_input-cpu2017.parquet
)

for dataset in "${datasets[@]}"; do
  tag="${dataset%.parquet}"
  "$PYTHON" -m agent_r1.vllm_infer.chat_binsize \
    --env optimizer \
    --api-key EMPTY \
    --api-base "$API_BASE" \
    --model agent \
    --temperature 0.7 \
    --top-p 0.8 \
    --max-tokens 4096 \
    --repetition-penalty 1.10 \
    --llvm-ir-dir "$LLVM_IR_DIR" \
    --llvm-tools-path "$LLVM_TOOLS_PATH" \
    --disable-ga \
    --result-jsonl "$RESULT_JSONL" \
    --input-file "${DATA_DIR}/${dataset}" \
    --per_record_log_dir "${RUN_DIR}/${tag}_per_record" \
    --no-color 2>&1 | tee "${RUN_DIR}/${tag}.log"
done

"$PYTHON" - "$RESULT_JSONL" "$BETTER_JSONL" <<'PY'
import json
import sys

source, target = sys.argv[1:]
records = []
with open(source, encoding="utf-8") as stream:
    for line in stream:
        if line.strip():
            records.append(json.loads(line))
better = [record for record in records if record["strictly_better_than_oz"]]
with open(target, "w", encoding="utf-8") as stream:
    for record in better:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
print(f"completed={len(records)} better_than_oz={len(better)}")
for record in better:
    print(
        f"{record['filename']} inference={record['inference_seconds']:.3f}s "
        f"ratio={record['size_ratio_oz_over_candidate']:.6f} "
        f"flags={record['candidate_flags']}"
    )
PY

echo "All records : $RESULT_JSONL"
echo "Better only : $BETTER_JSONL"
