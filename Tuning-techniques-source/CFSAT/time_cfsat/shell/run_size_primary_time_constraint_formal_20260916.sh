#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

GA_EVAL_WORKERS="${GA_EVAL_WORKERS:-1}" \
CFSAT_SPEC_BUILD_CPUS="${CFSAT_SPEC_BUILD_CPUS:-1}" \
python3 -B -u "$repo_root/shell/Phase4_2_size_primary_time_constraint.py" "$@"
