#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[stage 1/3] encode CPU2017 IR with original size vocabulary"
CFSAT_METRIC=size python3 -B -u "$repo_root/shell/Phase4_0_GenLLInputPygDataset.py" cpu2017

echo "[stage 2/3] predict all labels with original size model"
CFSAT_METRIC=size CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  python3 -B -u "$repo_root/shell/Phase4_1_llinput_SelectLabel.py"

python3 -B - "$repo_root/output/Phase4_llinput_size_Sel_Label.csv" <<'PY'
import csv
import sys
path = sys.argv[1]
with open(path, newline='') as f:
    rows = list(csv.DictReader(f))
names = [row['Filename'] for row in rows]
cpu = [name for name in names if name.startswith('cpu2017/')]
if len(rows) != 77 or len(set(names)) != 77 or len(cpu) != 12:
    raise SystemExit(
        f'CPU2017 label preflight failed: rows={len(rows)} unique={len(set(names))} '
        f'cpu2017={len(cpu)}; expected 77 total and 12 CPU2017 projects'
    )
print('[preflight] labels: 77 total, 12 unique CPU2017 projects', flush=True)
PY

echo "[stage 3/3] CPU2017 GA: ${GA_TIME_BUDGET:-5000}s, workers=${GA_EVAL_WORKERS:-1}"
CFSAT_METRIC=size \
CFSAT_SPEC_BUILD_CPUS="${CFSAT_SPEC_BUILD_CPUS:-1}" \
GA_EVAL_WORKERS="${GA_EVAL_WORKERS:-1}" \
python3 -B -u "$repo_root/shell/Phase4_2_geannvp_GAtest_llinput.py" cpu2017

echo "[formal done] size CPU2017 completed"
