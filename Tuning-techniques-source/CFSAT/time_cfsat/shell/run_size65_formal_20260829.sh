#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[stage 1/3] encode project IR with original size vocabulary"
for family in polybench others cbench; do
    CFSAT_METRIC=size python3 -B -u "$repo_root/shell/Phase4_0_GenLLInputPygDataset.py" "$family"
done

echo "[stage 2/3] predict labels with original size model"
CFSAT_METRIC=size CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  python3 -B -u "$repo_root/shell/Phase4_1_llinput_SelectLabel.py"

python3 -B - "$repo_root/output/Phase4_llinput_size_Sel_Label.csv" <<'PY'
import csv
import sys
path = sys.argv[1]
with open(path, newline='') as f:
    rows = list(csv.DictReader(f))
projects = [row['Filename'] for row in rows if not row['Filename'].startswith('cpu2017/')]
if len(projects) != 65 or len(set(projects)) != 65:
    raise SystemExit(
        f'size label preflight failed: rows={len(projects)} unique={len(set(projects))}; '
        'expected exactly 65 unique non-CPU2017 projects'
    )
print('[preflight] size labels: 65 unique non-CPU2017 projects', flush=True)
PY

echo "[stage 3/3] GA: ${GA_TIME_BUDGET:-5000}s, workers=${GA_EVAL_WORKERS:-1}"
CFSAT_METRIC=size \
GA_EXCLUDE_DATASETS=cpu2017 \
GA_EVAL_WORKERS="${GA_EVAL_WORKERS:-1}" \
python3 -B -u "$repo_root/shell/Phase4_2_geannvp_GAtest_llinput.py" "$@"

echo "[formal done] size65 completed"
