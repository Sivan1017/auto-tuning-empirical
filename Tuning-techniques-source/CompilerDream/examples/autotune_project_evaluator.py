import contextlib
import fcntl
import math
import os
import pathlib
import shutil
import statistics
import subprocess
import tempfile
import time

from autotune_flags import canonical_sequence
from wmlib.envs.compilergym_bed.llvm_env import (
    AUTOTUNE_CLANG,
    AUTOTUNE_BUILD_TIMEOUT,
    AUTOTUNE_RUN_TIMEOUT,
    _autotune_build_args,
    _autotune_project_paths,
    _autotune_run_args,
    _project_from_ll_path,
)


def _tool_from_clang(clang_path, name):
    return str(pathlib.Path(clang_path).resolve().parent / name)


def _run_checked(args, timeout, description, cwd=None):
    result = subprocess.run(
        args,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        timeout=timeout,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            f"{description} failed with exit code {result.returncode}: {detail[-4000:]}"
        )
    return result


def _optimize(input_ir, output_bc, opt_args, clang_path, timeout):
    opt = _tool_from_clang(clang_path, "opt")
    _run_checked(
        [opt, *opt_args, str(input_ir), "-o", str(output_bc)],
        timeout,
        f"opt {' '.join(opt_args) if opt_args else '<empty pipeline>'}",
    )


def _build(input_bc, dataset, project, paths, clang_path, timeout):
    args = _autotune_build_args(dataset, project, paths, clang_path)
    args = [str(input_bc) if arg == "$IN" else arg for arg in args]
    _run_checked(args, timeout, f"link {dataset}__{project}")
    exe = pathlib.Path(paths["exe"])
    if not exe.is_file():
        raise RuntimeError(f"link reported success but executable is missing: {exe}")
    return exe


def _text_size(exe, clang_path, timeout):
    llvm_size = _tool_from_clang(clang_path, "llvm-size")
    if not pathlib.Path(llvm_size).is_file():
        llvm_size = shutil.which("llvm-size")
    if not llvm_size:
        raise FileNotFoundError("llvm-size was not found beside clang or on PATH")
    result = _run_checked([llvm_size, str(exe)], timeout, "llvm-size")
    rows = [line.split() for line in result.stdout.splitlines() if line.strip()]
    if len(rows) < 2 or not rows[1][0].isdigit():
        raise RuntimeError(f"Unexpected llvm-size output: {result.stdout!r}")
    value = int(rows[1][0])
    if value <= 0:
        raise RuntimeError(f"Invalid .text size: {value}")
    return value


def _timeout(limit, remaining):
    if remaining is None:
        return limit
    seconds = remaining()
    if seconds <= 0:
        raise TimeoutError("Project budget exhausted")
    return min(limit, seconds)


def _runtime(dataset, project, paths, repeats, timeout, remaining=None):
    command = _autotune_run_args(dataset, project, paths)
    cwd = paths["run_dir"] if dataset == "cpu2017" else None
    samples = []
    for _ in range(repeats):
        limit = _timeout(timeout, remaining)
        start = time.perf_counter()
        _run_checked(command, limit, f"run {dataset}__{project}", cwd=cwd)
        samples.append(time.perf_counter() - start)
    return float(statistics.median(samples))


@contextlib.contextmanager
def _workload(paths, dataset):
    directory = pathlib.Path(paths["run_dir"])
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = [pathlib.Path(paths["exe"])]
        if dataset == "polybench":
            files.append(directory / "output.txt")
        with tempfile.TemporaryDirectory(dir=directory, prefix=".compilerdream-") as tmp:
            with contextlib.ExitStack() as restore:
                for path in files:
                    if path.exists() or path.is_symlink():
                        original = pathlib.Path(tmp) / path.name
                        path.replace(original)
                        restore.callback(original.replace, path)
                    else:
                        restore.callback(path.unlink, missing_ok=True)
                yield
    finally:
        os.close(fd)


def _measure_binary(ir_path, flags, dataset, project, paths, clang_path,
                    build_timeout, run_timeout, repeats, remaining, *, size, runtime):
    with tempfile.TemporaryDirectory(prefix=f"compilerdream-{dataset}-{project}-") as tmp:
        bc = pathlib.Path(tmp) / "pipeline.bc"
        _optimize(ir_path, bc, flags, clang_path, _timeout(build_timeout, remaining))
        with _workload(paths, dataset):
            exe = _build(bc, dataset, project, paths, clang_path, _timeout(build_timeout, remaining))
            text = _text_size(exe, clang_path, _timeout(build_timeout, remaining)) if size else None
            seconds = _runtime(dataset, project, paths, repeats, run_timeout, remaining) if runtime else None
    if any(v is not None and (v <= 0 or not math.isfinite(v)) for v in (text, seconds)):
        raise RuntimeError(f"Invalid binary measurement: size={text}, time={seconds}")
    return text, seconds


def measure_baseline(ir_path, metric, repeats=3,
                     clang_path=AUTOTUNE_CLANG,
                     build_timeout=AUTOTUNE_BUILD_TIMEOUT,
                     run_timeout=AUTOTUNE_RUN_TIMEOUT,
                     constrained=False, remaining=None):
    ir_path = pathlib.Path(ir_path).resolve()
    dataset, project = _project_from_ll_path(str(ir_path))
    paths = _autotune_project_paths(dataset, project)
    if metric not in ("size", "time"):
        raise ValueError(f"metric must be 'size' or 'time', got {metric!r}")
    if constrained and metric != "size":
        raise ValueError("Only size tuning supports the runtime constraint")
    if repeats <= 0:
        raise ValueError("repeats must be positive")

    def measure(flag):
        return _measure_binary(
            ir_path, [flag], dataset, project, paths, clang_path, build_timeout,
            run_timeout, repeats, remaining, size=flag == "-Oz", runtime=flag == "-O3",
        )

    result = {
        "metric": metric,
        "paths": paths,
        "baseline": "-Oz" if metric == "size" else "-O3",
        "baseline_value": measure("-Oz")[0] if metric == "size" else measure("-O3")[1],
        "repeats": repeats if metric == "time" or constrained else 1,
    }
    if constrained:
        result.update(secondary_baseline="-O3", secondary_baseline_value=measure("-O3")[1])
    return result


def evaluate_candidate_with_baseline(ir_path, candidate_flags, baseline_measurement,
                                     clang_path=AUTOTUNE_CLANG,
                                     build_timeout=AUTOTUNE_BUILD_TIMEOUT,
                                     run_timeout=AUTOTUNE_RUN_TIMEOUT,
                                     allow_repeated_flags=False, remaining=None):
    ir_path = pathlib.Path(ir_path).resolve()
    dataset, project = _project_from_ll_path(str(ir_path))
    paths = baseline_measurement.get("paths") or _autotune_project_paths(dataset, project)
    metric = baseline_measurement["metric"]
    if not allow_repeated_flags and len(candidate_flags) != len(set(candidate_flags)):
        raise ValueError("candidate_flags contains duplicates")

    constrained = "secondary_baseline_value" in baseline_measurement
    size, seconds = _measure_binary(
        ir_path, canonical_sequence(candidate_flags), dataset, project, paths, clang_path,
        build_timeout, run_timeout, baseline_measurement["repeats"], remaining,
        size=metric == "size", runtime=metric == "time" or constrained,
    )
    candidate_value = size if metric == "size" else seconds
    baseline_value = baseline_measurement["baseline_value"]
    result = {
        "metric": metric,
        "baseline": baseline_measurement["baseline"],
        "baseline_value": baseline_value,
        "candidate_value": candidate_value,
        "score": baseline_value / candidate_value,
        "repeats": baseline_measurement["repeats"],
    }
    if constrained:
        result.update(
            secondary_baseline=baseline_measurement["secondary_baseline"],
            secondary_baseline_value=baseline_measurement["secondary_baseline_value"],
            secondary_candidate_value=seconds,
            secondary_ratio=baseline_measurement["secondary_baseline_value"] / seconds,
        )
    return result


def evaluate_pipeline(ir_path, candidate_flags, metric, repeats=3,
                      clang_path=AUTOTUNE_CLANG,
                      build_timeout=AUTOTUNE_BUILD_TIMEOUT,
                      run_timeout=AUTOTUNE_RUN_TIMEOUT,
                      allow_repeated_flags=False):
    baseline = measure_baseline(
        ir_path, metric, repeats=repeats, clang_path=clang_path,
        build_timeout=build_timeout, run_timeout=run_timeout,
    )
    return evaluate_candidate_with_baseline(
        ir_path, candidate_flags, baseline, clang_path=clang_path,
        build_timeout=build_timeout, run_timeout=run_timeout,
        allow_repeated_flags=allow_repeated_flags,
    )
