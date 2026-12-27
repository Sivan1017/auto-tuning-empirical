#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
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
    parser.add_argument("--skip-project", action="append", default=[])
    parser.add_argument("--max-no-progress", type=int, default=3)
    return parser.parse_args()


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def observation_counts(path: Path) -> Counter:
    counts = Counter()
    if not path.exists():
        return counts
    with path.open(encoding="utf-8", errors="replace") as stream:
        for raw in stream:
            try:
                record = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if record.get("kind") == "observation":
                counts[record.get("project")] += 1
    return counts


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
    skipped = set(args.skip_project)
    unknown_skips = skipped - set(projects)
    if unknown_skips:
        raise ValueError(f"skip projects not present in shard: {sorted(unknown_skips)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / f"{args.compiler}-dual-metric-observations.jsonl"
    status_path = args.output_dir / f"{args.compiler}-completion-status.jsonl"
    no_progress = Counter()

    while True:
        counts = observation_counts(raw_path)
        pending = [
            project for project in projects
            if project not in skipped and counts[project] < args.sequences_per_project
        ]
        if not pending:
            print(
                f"COMPLETION FINISHED compiler={args.compiler} "
                f"eligible={len(projects) - len(skipped)} skipped={len(skipped)}",
                flush=True,
            )
            return 0

        runnable = [p for p in pending if no_progress[p] < args.max_no_progress]
        if not runnable:
            print(f"COMPLETION STALLED pending={pending}", flush=True)
            return 2

        print(
            f"COMPLETION ROUND pending={len(pending)} "
            f"remaining={sum(args.sequences_per_project - counts[p] for p in pending)}",
            flush=True,
        )
        for project in runnable:
            before = observation_counts(raw_path)[project]
            if before >= args.sequences_per_project:
                continue
            timeout = args.cpu2017_timeout if project.startswith("cpu2017_") else args.normal_timeout
            started = time.time()
            append_jsonl(status_path, {
                "event": "start", "compiler": args.compiler, "project": project,
                "before": before, "target": args.sequences_per_project,
                "timeout_seconds": timeout, "time": started,
            })
            print(f"COMPLETE {project} before={before}/500 timeout={timeout}", flush=True)
            command = [
                sys.executable, str(SCRIPT_DIR / "generate_pdcat_crossfold_training.py"),
                "--compiler", args.compiler,
                "--project", project,
                "--sequences-per-project", str(args.sequences_per_project),
                "--seed", str(args.seed),
                "--baseline-time-repeats", str(args.baseline_time_repeats),
                "--candidate-time-repeats", str(args.candidate_time_repeats),
                "--collect-only", "--output-dir", str(args.output_dir),
            ]
            process = subprocess.Popen(command, cwd=SCRIPT_DIR, start_new_session=True)
            result = "done"
            try:
                return_code = process.wait(timeout=timeout)
                if return_code != 0:
                    result = "error"
            except subprocess.TimeoutExpired:
                result = "timeout"
                stop_group(process)
                return_code = process.returncode

            after = observation_counts(raw_path)[project]
            if after <= before:
                no_progress[project] += 1
            else:
                no_progress[project] = 0
            append_jsonl(status_path, {
                "event": result, "compiler": args.compiler, "project": project,
                "before": before, "after": after, "target": args.sequences_per_project,
                "elapsed_seconds": time.time() - started, "return_code": return_code,
                "no_progress_attempts": no_progress[project], "time": time.time(),
            })
            print(
                f"COMPLETE RESULT {project} result={result} after={after}/500 "
                f"no_progress={no_progress[project]}", flush=True,
            )


if __name__ == "__main__":
    raise SystemExit(main())
