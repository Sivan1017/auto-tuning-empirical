#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
shard_count="${GA_SHARD_COUNT:-1}"
export GA_EVAL_WORKERS="${GA_EVAL_WORKERS:-1}"
export CFSAT_SPEC_BUILD_CPUS="${CFSAT_SPEC_BUILD_CPUS:-1}"
if [[ ! "$shard_count" =~ ^[1-9][0-9]*$ ]]; then
    echo "[fatal] GA_SHARD_COUNT must be a positive integer" >&2
    exit 1
fi
if ((shard_count == 1)); then
    exec python3 -B -u "$repo_root/shell/Phase4_2_size_primary_time_constraint.py" "$@"
fi

parent="$repo_root/output"
if [[ -n "${TUNING_RESULTS:-}" ]]; then
    parent="$(dirname "$TUNING_RESULTS")"
fi
mkdir -p "$parent"
run_dir="$(mktemp -d "$parent/cfsat-shards.XXXXXXXX")"
declare -a shard_results shard_logs pids
echo "[coordinator] shards=$shard_count logs=$run_dir"
for ((shard=0; shard<shard_count; shard++)); do
    shard_results[$shard]="$run_dir/shard$shard.csv"
    shard_logs[$shard]="$run_dir/shard$shard.log"
    GA_SHARD_COUNT="$shard_count" \
    GA_SHARD_INDEX="$shard" \
    GA_OUTPUT_CSV="${shard_results[$shard]}" \
    GA_TRACE_CSV="$run_dir/trace$shard.csv" \
    setsid python3 -B -u "$repo_root/shell/Phase4_2_size_primary_time_constraint.py" "$@" \
        >"${shard_logs[$shard]}" 2>&1 &
    pids[$shard]=$!
    echo "[coordinator] shard=$shard pid=${pids[$shard]}"
done

stop_children() {
    echo "[coordinator] received stop signal; terminating shard processes" >&2
    for pid in "${pids[@]}"; do
        kill -- "-$pid" 2>/dev/null || true
    done
    wait || true
    exit 130
}
trap stop_children INT TERM HUP

failed=0
for ((shard=0; shard<shard_count; shard++)); do
    if wait "${pids[$shard]}"; then
        echo "[coordinator] shard=$shard completed"
    else
        status=$?
        echo "[coordinator] shard=$shard failed status=$status log=${shard_logs[$shard]}" >&2
        failed=1
    fi
done

if ((failed)); then
    echo "[fatal] at least one shard failed; merge not attempted" >&2
    exit 1
fi

if [[ -n "${TUNING_RESULTS:-}" ]]; then
    echo "[coordinator] final=$TUNING_RESULTS"
else
    python3 -B "$repo_root/shell/merge_size_primary_time_constraint_results.py" \
        --output "$run_dir/merged.csv" "${shard_results[@]}"
fi
