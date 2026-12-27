import json
import math
import os
import pathlib
import traceback


PROJECT_BUDGET = 5000
DATASET_ROOT = pathlib.Path(os.environ.get("TUNING_DATASET_ROOT", "/data/ningran/auto-tuning-dataset")).resolve() / "ll_input"
CHILD_ENTRY = "_COMPILERDREAM_SWEEP_ENTRY"


def project_key(entry):
    return pathlib.Path(entry).stem.replace("__", "_", 1)


def sweep_objective():
    metric = os.environ.get("AUTOTUNE_METRIC", os.environ.get("TUNING_METRIC", "size_time")).lower()
    if metric in ("size_time", "size_constrained", "constrained"):
        return "size", True
    constrained = os.environ.get("AUTOTUNE_CONSTRAINED", os.environ.get("TUNING_CONSTRAINED", "0"))
    if metric not in ("size", "time") or constrained not in ("0", "1"):
        raise ValueError("Use AUTOTUNE_METRIC=size_time, size or time and AUTOTUNE_CONSTRAINED=0 or 1")
    if constrained == "1" and metric != "size":
        raise ValueError("Only size tuning supports the runtime constraint")
    return metric, constrained == "1"


def sweep_directory(logdir):
    destination = os.environ.get("TUNING_RESULTS")
    if destination:
        output = pathlib.Path(destination).expanduser().absolute()
        directory = output.with_name(output.name + ".sweep")
        if CHILD_ENTRY not in os.environ:
            if output.exists() and output.stat().st_size:
                raise FileExistsError(f"Choose a fresh TUNING_RESULTS path: {output}")
            directory.mkdir(parents=True, exist_ok=False)
        return directory
    metric, constrained = sweep_objective()
    mode = "size_time" if constrained else metric
    seed = os.environ.get("TUNING_SEED", "default")
    directory = pathlib.Path(logdir).expanduser() / f"online_{mode}_seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_metadata():
    if CHILD_ENTRY in os.environ:
        return [os.environ[CHILD_ENTRY]]
    path = DATASET_ROOT / os.environ.get("AUTOTUNE_SWEEP_METADATA", "metadata_autotune.json")
    with path.open(encoding="utf-8") as stream:
        entries = json.load(stream)
    limit = int(os.environ.get("AUTOTUNE_SWEEP_LIMIT", "0"))
    entries = entries[:limit] if limit > 0 else entries
    if not entries or len(set(map(project_key, entries))) != len(entries):
        raise ValueError("Expected a nonempty list of distinct projects")
    return entries


def evaluate_prefixes(run, prefixes, measure, length_results):
    prefixes = iter(prefixes)
    while not run.expired():
        flags = next(prefixes, None)
        if flags is None or run.expired():
            break
        length = len(flags)
        try:
            measurement = measure(flags)
        except Exception as exc:
            if run.expired():
                break
            length_results[str(length)] = {
                "status": "failed",
                "error": "".join(traceback.format_exception_only(type(exc), exc)).strip(),
            }
            print(f"  length={length:3d} failed: {exc}")
            continue
        elapsed = run.elapsed()
        if run.expired():
            break
        secondary = measurement.get("secondary_ratio")
        improved = run.consider(flags, measurement["score"], secondary, elapsed=elapsed)
        feasible = secondary is None or secondary > 1.0
        length_results[str(length)] = {
            **measurement,
            "status": "ok" if feasible else "infeasible",
            "num_enabled_flags": length,
            "enabled_flags": flags,
            "elapsed": elapsed,
        }
        print(
            f"  length={length:3d} score={measurement['score']:.6f} "
            f"secondary={secondary} elapsed={elapsed:.2f}s new_best={improved}"
        )


def dump_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
    tmp.replace(path)


def load_results(path):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_summary(logdir, results):
    scores = [value["best_score"] for value in results.values() if value.get("status") == "ok"]
    failed = [key for key, value in results.items() if value.get("status") != "ok"]
    summary = {
        "count_ok": len(scores),
        "count_failed": len(failed),
        "score_geomean": math.exp(sum(map(math.log, scores)) / len(scores)) if scores else None,
        "score_mean": sum(scores) / len(scores) if scores else None,
        "score_min": min(scores, default=None),
        "score_max": max(scores, default=None),
        "failed": failed,
    }
    dump_json(logdir / "length_sweep_summary.json", summary)
    return summary
