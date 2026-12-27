#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compiler", choices=("clang", "gcc"), required=True)
    parser.add_argument("--project-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequences-per-project", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument("--baseline-time-repeats", type=int, default=5)
    parser.add_argument("--candidate-time-repeats", type=int, default=1)
    parser.add_argument("--normal-timeout", type=int, default=8000)
    parser.add_argument("--cpu2017-timeout", type=int, default=23000)
    return parser.parse_args()


def append_status(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def stop_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def main() -> int:
    args = parse_args()
    projects = [
        line.strip()
        for line in args.project_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not projects or len(projects) != len(set(projects)):
        raise ValueError("project file must contain a non-empty unique project list")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.output_dir / f"{args.compiler}-shard-status.jsonl"
    completed = 0
    failed = 0
    print(
        f"SHARD START compiler={args.compiler} projects={len(projects)} "
        f"sequences_per_project={args.sequences_per_project}",
        flush=True,
    )
    for index, project in enumerate(projects, 1):
        timeout = args.cpu2017_timeout if project.startswith("cpu2017_") else args.normal_timeout
        started = time.time()
        append_status(status_path, {
            "event": "start", "compiler": args.compiler, "project": project,
            "project_index": index, "project_total": len(projects), "time": started,
            "timeout_seconds": timeout,
        })
        print(f"SHARD PROJECT {index}/{len(projects)} {project} timeout={timeout}", flush=True)
        command = [
            sys.executable,
            str(SCRIPT_DIR / "generate_pdcat_crossfold_training.py"),
            "--compiler", args.compiler,
            "--project", project,
            "--sequences-per-project", str(args.sequences_per_project),
            "--seed", str(args.seed),
            "--baseline-time-repeats", str(args.baseline_time_repeats),
            "--candidate-time-repeats", str(args.candidate_time_repeats),
            "--collect-only",
            "--output-dir", str(args.output_dir),
        ]
        process = subprocess.Popen(command, cwd=SCRIPT_DIR, start_new_session=True)
        result = "done"
        return_code = None
        try:
            return_code = process.wait(timeout=timeout)
            if return_code != 0:
                result = "error"
        except subprocess.TimeoutExpired:
            result = "timeout"
            stop_group(process)
            return_code = process.returncode

        elapsed = time.time() - started
        append_status(status_path, {
            "event": result, "compiler": args.compiler, "project": project,
            "project_index": index, "project_total": len(projects), "time": time.time(),
            "elapsed_seconds": elapsed, "return_code": return_code,
        })
        if result == "done":
            completed += 1
        else:
            failed += 1
        print(
            f"SHARD RESULT {project} result={result} return_code={return_code} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    print(
        f"SHARD COMPLETE compiler={args.compiler} completed={completed} failed={failed} "
        f"total={len(projects)}",
        flush=True,
    )
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
