import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import traceback

from sweep_utils import (
    CHILD_ENTRY,
    PROJECT_BUDGET,
    dump_json,
    load_metadata,
    load_results,
    project_key,
    sweep_directory,
    write_summary,
)


def _arg_value(args, name):
    for index, arg in enumerate(args):
        if arg == name and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None


def _mark_failed(result_path, key, entry, reason, extra=None):
    results = load_results(result_path)
    value = {
        "status": "failed",
        "entry": entry,
        "error": reason,
    }
    if extra:
        value.update(extra)
    results[key] = value
    dump_json(result_path, results)
    return results


def main():
    child_args = sys.argv[1:]
    logdir_arg = _arg_value(child_args, "--logdir")
    if not logdir_arg:
        raise ValueError("run_length_sweep_resumable.py requires --logdir in child args")
    metadata = load_metadata()
    logdir = sweep_directory(logdir_arg)
    result_path = logdir / "length_sweep_results.json"

    per_benchmark_timeout = int(os.environ.get("AUTOTUNE_BENCHMARK_WALL_TIMEOUT", PROJECT_BUDGET + 600))
    retry_failed = os.environ.get("AUTOTUNE_RETRY_FAILED", "0") == "1"

    print(
        f"Resumable length sweep driver: benchmarks={len(metadata)} "
        f"timeout={per_benchmark_timeout}s retry_failed={retry_failed} logdir={logdir}",
        flush=True,
    )

    for index, entry in enumerate(metadata, 1):
        key = project_key(entry)
        results = load_results(result_path)
        status = results.get(key, {}).get("status")
        if status == "ok" or (status == "failed" and not retry_failed):
            print(f"[{index}/{len(metadata)}] skip {key} status={status}", flush=True)
            continue

        env = os.environ.copy()
        env[CHILD_ENTRY] = entry

        cmd = [
            sys.executable,
            "-B",
            "-u",
            str(pathlib.Path(__file__).with_name("autotune_length_sweep.py")),
            *child_args,
        ]
        print(f"\n[{index}/{len(metadata)}] run {key}", flush=True)
        start = time.monotonic()
        proc = subprocess.Popen(cmd, env=env, start_new_session=True)
        try:
            returncode = proc.wait(timeout=per_benchmark_timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            elapsed = time.monotonic() - start
            reason = f"benchmark wall timeout after {per_benchmark_timeout}s"
            results = _mark_failed(
                result_path,
                key,
                entry,
                reason,
                {"elapsed_wall_seconds": elapsed},
            )
            print(f"[{index}/{len(metadata)}] TIMEOUT {key}: {reason}", flush=True)
            write_summary(logdir, results)
            continue

        elapsed = time.monotonic() - start
        results = load_results(result_path)
        if returncode != 0:
            reason = f"child exited with code {returncode}"
            results = _mark_failed(
                result_path,
                key,
                entry,
                reason,
                {"elapsed_wall_seconds": elapsed},
            )
            print(f"[{index}/{len(metadata)}] FAILED {key}: {reason}", flush=True)
        else:
            final_status = results.get(key, {}).get("status")
            print(
                f"[{index}/{len(metadata)}] done {key} status={final_status} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
        write_summary(logdir, results)

    results = load_results(result_path)
    summary = write_summary(logdir, results)
    print("\nDriver summary", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
