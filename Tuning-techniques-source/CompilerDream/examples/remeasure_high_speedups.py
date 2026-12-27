import collections
import json
import math
import os
import pathlib
import statistics
import subprocess
import tempfile
import time
import traceback
import sys

sys.path.append(str(pathlib.Path(__file__).parent))
sys.path.append(str(pathlib.Path(__file__).parent.parent))

from autotune_flags import canonical_sequence
from autotune_project_evaluator import _build, _optimize, _run_checked
from wmlib.envs.compilergym_bed.llvm_env import (
    AUTOTUNE_CLANG,
    _autotune_project_paths,
    _autotune_run_args,
    _project_from_ll_path,
)


FULL_RESULTS = pathlib.Path(
    "/tmp/compilerdream_length_sweep_full_sequential_20260901_bg/length_sweep_results.json"
)
RETRY_RESULTS = pathlib.Path(
    "/tmp/compilerdream_timeout_retry_random10_20260903/length_sweep_results.json"
)
OUTDIR = pathlib.Path(
    os.environ.get(
        "AUTOTUNE_REMEASURE_LOGDIR",
        "/tmp/compilerdream_remeasure_high_speedups_repeat3_20260903",
    )
)


def _load_json(path, default):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f, object_pairs_hook=collections.OrderedDict)
    return default


def _dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
    tmp.replace(path)


def _merge_successful_results(paths):
    merged = collections.OrderedDict()
    for path in paths:
        data = _load_json(path, collections.OrderedDict())
        for key, value in data.items():
            if value.get("status") == "ok":
                merged[key] = value
    return merged


def _runtime_samples(dataset, project, paths, repeats, timeout):
    command = _autotune_run_args(dataset, project, paths)
    samples = []
    for repeat_index in range(repeats):
        start = time.perf_counter()
        _run_checked(command, timeout, f"run {dataset}__{project} repeat={repeat_index + 1}")
        samples.append(time.perf_counter() - start)
    return samples


def _stat_path(path):
    path = pathlib.Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False}
    st = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "size": st.st_size,
        "mtime": st.st_mtime,
    }


def _remeasure_one(key, value, repeats, clang_path, build_timeout, run_timeout):
    ir_path = pathlib.Path(value["source_ir"]).resolve()
    candidate_flags = canonical_sequence(value["best_enabled_flags"])
    dataset, project = _project_from_ll_path(str(ir_path))
    paths = _autotune_project_paths(dataset, project)

    with tempfile.TemporaryDirectory(prefix=f"compilerdream-{dataset}-{project}-remeasure-") as tmp:
        tmp = pathlib.Path(tmp)

        baseline_bc = tmp / "baseline.bc"
        _optimize(ir_path, baseline_bc, ["-O3"], clang_path, build_timeout)
        baseline_exe_before = _stat_path(paths["exe"])
        baseline_exe = _build(baseline_bc, dataset, project, paths, clang_path, build_timeout)
        baseline_exe_after = _stat_path(baseline_exe)
        baseline_samples = _runtime_samples(dataset, project, paths, repeats, run_timeout)
        baseline_median = float(statistics.median(baseline_samples))

        candidate_bc = tmp / "candidate.bc"
        _optimize(ir_path, candidate_bc, candidate_flags, clang_path, build_timeout)
        candidate_exe_before = _stat_path(paths["exe"])
        candidate_exe = _build(candidate_bc, dataset, project, paths, clang_path, build_timeout)
        candidate_exe_after = _stat_path(candidate_exe)
        candidate_samples = _runtime_samples(dataset, project, paths, repeats, run_timeout)
        candidate_median = float(statistics.median(candidate_samples))

    if baseline_median <= 0:
        raise RuntimeError(f"Invalid baseline median runtime: {baseline_median}")
    if candidate_median <= 0:
        raise RuntimeError(f"Invalid candidate median runtime: {candidate_median}")

    return {
        "status": "ok",
        "source_key": key,
        "source_ir": str(ir_path),
        "metric": "time",
        "baseline": "-O3",
        "repeats": repeats,
        "best_length": value["best_length"],
        "best_enabled_flags": candidate_flags,
        "original_best_score": value["best_score"],
        "baseline_samples": baseline_samples,
        "candidate_samples": candidate_samples,
        "baseline_value": baseline_median,
        "candidate_value": candidate_median,
        "score": baseline_median / candidate_median,
        "baseline_exe_before": baseline_exe_before,
        "baseline_exe_after": baseline_exe_after,
        "candidate_exe_before": candidate_exe_before,
        "candidate_exe_after": candidate_exe_after,
    }


def _summary(results):
    scores = [
        value["score"]
        for value in results.values()
        if value.get("status") == "ok" and value.get("score", 0) > 0
    ]
    failed = [key for key, value in results.items() if value.get("status") != "ok"]
    return {
        "count_ok": len(scores),
        "count_failed": len(failed),
        "score_geomean": (
            math.exp(sum(math.log(score) for score in scores) / len(scores))
            if scores
            else float("nan")
        ),
        "score_mean": sum(scores) / len(scores) if scores else float("nan"),
        "score_min": min(scores) if scores else float("nan"),
        "score_max": max(scores) if scores else float("nan"),
        "failed": failed,
    }


def main():
    threshold = float(os.environ.get("AUTOTUNE_REMEASURE_THRESHOLD", "1.5"))
    repeats = int(os.environ.get("AUTOTUNE_REMEASURE_REPEATS", "3"))
    build_timeout = int(os.environ.get("AUTOTUNE_REMEASURE_BUILD_TIMEOUT", "3600"))
    run_timeout = int(os.environ.get("AUTOTUNE_REMEASURE_RUN_TIMEOUT", "3600"))
    clang_path = os.environ.get("AUTOTUNE_REMEASURE_CLANG", AUTOTUNE_CLANG)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    result_path = OUTDIR / "remeasure_results.json"
    summary_path = OUTDIR / "remeasure_summary.json"
    results = _load_json(result_path, collections.OrderedDict())

    merged = _merge_successful_results([FULL_RESULTS, RETRY_RESULTS])
    selected = collections.OrderedDict(
        (key, value)
        for key, value in merged.items()
        if value.get("best_score", 0) > threshold
    )
    _dump_json(
        OUTDIR / "selected_manifest.json",
        {
            "threshold": threshold,
            "repeats": repeats,
            "build_timeout": build_timeout,
            "run_timeout": run_timeout,
            "full_results": str(FULL_RESULTS),
            "retry_results": str(RETRY_RESULTS),
            "selected": [
                {
                    "key": key,
                    "original_best_score": value["best_score"],
                    "best_length": value["best_length"],
                    "source_ir": value["source_ir"],
                }
                for key, value in selected.items()
            ],
        },
    )

    print(
        f"Remeasuring {len(selected)} points with original speedup > {threshold}; "
        f"repeats={repeats}",
        flush=True,
    )
    for index, (key, value) in enumerate(selected.items(), 1):
        if results.get(key, {}).get("status") == "ok":
            print(f"[{index}/{len(selected)}] skip {key}", flush=True)
            continue
        print(
            f"\n[{index}/{len(selected)}] {key} "
            f"orig_score={value['best_score']:.6f} len={value['best_length']}",
            flush=True,
        )
        try:
            measured = _remeasure_one(
                key,
                value,
                repeats=repeats,
                clang_path=clang_path,
                build_timeout=build_timeout,
                run_timeout=run_timeout,
            )
            results[key] = measured
            print(
                f"  OK score={measured['score']:.6f} "
                f"baseline_median={measured['baseline_value']:.6f} "
                f"candidate_median={measured['candidate_value']:.6f}",
                flush=True,
            )
            print(f"  baseline_samples={measured['baseline_samples']}", flush=True)
            print(f"  candidate_samples={measured['candidate_samples']}", flush=True)
            print(
                f"  candidate_exe={measured['candidate_exe_after']['path']} "
                f"size={measured['candidate_exe_after'].get('size')}",
                flush=True,
            )
        except Exception as exc:
            results[key] = {
                "status": "failed",
                "source_key": key,
                "source_ir": value.get("source_ir"),
                "original_best_score": value.get("best_score"),
                "best_length": value.get("best_length"),
                "best_enabled_flags": value.get("best_enabled_flags"),
                "error": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            }
            print(f"  FAILED {key}: {exc}", flush=True)
        finally:
            _dump_json(result_path, results)
            _dump_json(summary_path, _summary(results))

    print("\nSummary", flush=True)
    print(json.dumps(_summary(results), indent=2), flush=True)
    print("results", result_path, flush=True)


if __name__ == "__main__":
    main()
