#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
TECHNIQUES_DIR = SCRIPT_DIR.parents[3]
sys.path.insert(0, str(TECHNIQUES_DIR))

import my_api
from PDCAT_project import (
    _CLANG_O1_PASS_NAMES,
    parse_constraints,
    seq_to_str,
)


DEFAULT_SPLIT = SCRIPT_DIR / "pdcat_three_fold_split.txt"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "crossfold_training"
FOLDS = ("A", "B", "C")
TRAIN_FOLDS = {
    "A": ("B", "C"),
    "B": ("A", "C"),
    "C": ("A", "B"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect dual-metric PDCAT training data and build three-fold files."
    )
    parser.add_argument("--compiler", choices=("clang", "gcc"), required=True)
    parser.add_argument("--sequences-per-project", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument("--baseline-time-repeats", type=int, default=5)
    parser.add_argument("--candidate-time-repeats", type=int, default=1)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--project",
        action="append",
        dest="projects",
        metavar="NAME",
        help="Collect only this project (repeat for multiple projects).",
    )
    parser.add_argument(
        "--project-file",
        type=Path,
        help="Collect projects listed one per line; blank lines and # comments are ignored.",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Collect the selected projects but do not require/build full-fold files.",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Do not compile; rebuild the six training files from existing JSONL data.",
    )
    args = parser.parse_args()
    if args.sequences_per_project <= 0:
        parser.error("--sequences-per-project must be positive")
    if args.baseline_time_repeats <= 0 or args.candidate_time_repeats <= 0:
        parser.error("measurement repeat counts must be positive")
    return args


def read_split(path: Path, expected_projects: Iterable[str], seed: int = 20260806) -> dict[str, list[str]]:
    expected = set(expected_projects)
    folds = {name: [] for name in FOLDS}
    current = None
    if path == DEFAULT_SPLIT and not path.exists():
        projects = sorted(expected)
        random.Random(seed).shuffle(projects)
        folds = {name: projects[i::len(FOLDS)] for i, name in enumerate(FOLDS)}
        print(f"Using a generated three-fold split (seed={seed}): {folds}")
        lines = []
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            if current not in folds:
                raise ValueError(f"{path}:{line_number}: unknown fold {current!r}")
            continue
        if current is None:
            raise ValueError(f"{path}:{line_number}: project appears before a fold header")
        folds[current].append(line)

    flattened = [project for fold in FOLDS for project in folds[fold]]
    counts = Counter(flattened)
    duplicates = sorted(project for project, count in counts.items() if count != 1)
    unknown = sorted(set(flattened) - expected)
    missing = sorted(expected - set(flattened))
    if duplicates or unknown or missing:
        raise ValueError(
            "invalid split: "
            f"duplicates={duplicates}, unknown={unknown}, missing={missing}"
        )
    if sorted(map(len, folds.values())) != [25, 26, 26]:
        raise ValueError(f"expected fold sizes 25/26/26, got {dict(map(lambda x: (x, len(folds[x])), FOLDS))}")
    return folds


def read_flags(path: Path) -> list[str]:
    flags = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(flags) != len(set(flags)):
        raise ValueError(f"duplicate flags in {path}")
    return flags


def compiler_configuration(compiler: str, recorder: my_api.AbsolutePathRecorder):
    if compiler == "clang":
        compiler_path = recorder.to_tune_clang_path
        flags_path = Path(recorder.clang_tuning_flags_path)
        constraints_path = SCRIPT_DIR / "clang_constraints.txt"
    else:
        compiler_path = recorder.to_tune_gcc_path
        flags_path = Path(recorder.gcc_tuning_flags_path)
        constraints_path = SCRIPT_DIR / "constraints.txt"
    return compiler_path, flags_path, constraints_path


def violates_constraints(seq: list[int], constraints: dict, flag_index: dict[str, int]) -> bool:
    for left, right in constraints["strong_dependency"]:
        if left in flag_index and right in flag_index:
            if seq[flag_index[left]] == 0 and seq[flag_index[right]] == 1:
                return True
    for left, right in constraints["weak_dependency"]:
        if left in flag_index and right in flag_index:
            if seq[flag_index[left]] == 1 and seq[flag_index[right]] == 0:
                return True
    for left, right in constraints["synergistic_relationship"]:
        if left in flag_index and right in flag_index:
            if seq[flag_index[left]] + seq[flag_index[right]] == 1:
                return True
    return False


def candidate_rng(seed: int, compiler: str, project: str) -> random.Random:
    material = f"{seed}:{compiler}:{project}".encode("utf-8")
    derived_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(derived_seed)


def generate_candidates(
    compiler: str,
    project: str,
    count: int,
    seed: int,
    flags: list[str],
    constraints: dict,
) -> list[list[int]]:
    rng = candidate_rng(seed, compiler, project)
    flag_index = {flag: index for index, flag in enumerate(flags)}
    if compiler == "clang":
        missing = _CLANG_O1_PASS_NAMES - set(flags)
        if missing:
            raise ValueError(f"Clang flag file is missing O1 passes: {sorted(missing)}")
        fixed_mask = [flag in _CLANG_O1_PASS_NAMES for flag in flags]
    else:
        if len(flags) <= 47:
            raise ValueError("GCC PDCAT expects 47 fixed -O1 flags followed by explored flags")
        fixed_mask = [index < 47 for index in range(len(flags))]

    candidates: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    while len(candidates) < count:
        seq = [1 if fixed else rng.randint(0, 1) for fixed in fixed_mask]
        key = tuple(seq)
        if key in seen or violates_constraints(seq, constraints, flag_index):
            continue
        seen.add(key)
        candidates.append(seq)
    return candidates


def positive_number(value) -> float | None:
    if value is False or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_raw(path: Path) -> tuple[dict[str, dict], dict[tuple[str, int], dict]]:
    baselines: dict[str, dict] = {}
    observations: dict[tuple[str, int], dict] = {}
    if not path.exists():
        return baselines, observations
    with path.open(encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if record.get("kind") == "baseline":
                baselines[record["project"]] = record
            elif record.get("kind") == "observation":
                observations[(record["project"], int(record["candidate_index"]))] = record
    return baselines, observations


def measure_baselines(project: str, compiler_path: str, time_repeats: int) -> dict:
    if my_api.compileProject(project, "-O3", compiler_path) is False:
        raise RuntimeError(f"{project}: failed to compile -O3 time baseline")
    time_base = positive_number(my_api.get_perf(project, "time", repeat_time=time_repeats))
    if time_base is None:
        raise RuntimeError(f"{project}: failed to measure -O3 time baseline")

    if my_api.compileProject(project, "-Oz", compiler_path) is False:
        raise RuntimeError(f"{project}: failed to compile -Oz size baseline")
    size_base = positive_number(my_api.get_perf(project, "size"))
    if size_base is None:
        raise RuntimeError(f"{project}: failed to measure -Oz size baseline")
    return {"time": time_base, "size": size_base}


def measure_candidate(
    project: str,
    seq: list[int],
    flags: list[str],
    compiler_path: str,
    baselines: dict,
    time_repeats: int,
) -> dict:
    option_string = "-O2 " + seq_to_str(seq, flags, compiler_path=compiler_path)
    started = time.time()
    if my_api.compileProject(project, option_string, compiler_path) is False:
        return {
            "compile_ok": False,
            "size": None,
            "time": None,
            "size_ratio": None,
            "time_ratio": None,
            "elapsed_seconds": time.time() - started,
        }

    size_value = positive_number(my_api.get_perf(project, "size"))
    time_value = positive_number(my_api.get_perf(project, "time", repeat_time=time_repeats))
    return {
        "compile_ok": True,
        "size": size_value,
        "time": time_value,
        "size_ratio": baselines["size"] / size_value if size_value else None,
        "time_ratio": baselines["time"] / time_value if time_value else None,
        "elapsed_seconds": time.time() - started,
    }


def write_sequence_file(path: Path, sequences: list[list[int]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for seq in sequences:
            stream.write(",".join(map(str, seq)) + "\n")
    temporary.replace(path)


def build_training_files(
    compiler: str,
    folds: dict[str, list[str]],
    observations: dict[tuple[str, int], dict],
    expected_count: int,
    output_dir: Path,
    require_complete: bool,
) -> list[Path]:
    if require_complete:
        missing = [
            (project, index)
            for fold in FOLDS
            for project in folds[fold]
            for index in range(expected_count)
            if (project, index) not in observations
        ]
        if missing:
            raise RuntimeError(
                f"cannot build final files: {len(missing)} observations are missing; "
                f"first missing={missing[0]}"
            )

    project_to_fold = {
        project: fold for fold in FOLDS for project in folds[fold]
    }
    written = []
    for metric in ("time", "size"):
        ratio_key = f"{metric}_ratio"
        for test_fold in FOLDS:
            allowed = set(TRAIN_FOLDS[test_fold])
            selected = [
                record["sequence"]
                for (_, _), record in sorted(observations.items())
                if project_to_fold[record["project"]] in allowed
                and positive_number(record.get(ratio_key)) is not None
                and float(record[ratio_key]) > 1.0
            ]
            path = output_dir / f"{compiler}-{metric}-test_{test_fold}.txt"
            write_sequence_file(path, selected)
            written.append(path)
            print(f"WROTE {path} sequences={len(selected)}")
    return written


def main() -> int:
    args = parse_args()
    recorder = my_api.AbsolutePathRecorder()
    projects = list(recorder.project_name_to_srcpath)
    if len(projects) != 77:
        raise RuntimeError(f"my_api.py currently exposes {len(projects)} projects, expected 77")

    folds = read_split(args.split_file.resolve(), projects, args.seed)
    requested_projects = list(args.projects or [])
    if args.project_file:
        requested_projects.extend(
            line.strip()
            for line in args.project_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    selected_projects = projects
    if requested_projects:
        duplicates = sorted(
            name for name, count in Counter(requested_projects).items() if count > 1
        )
        if duplicates:
            raise ValueError(f"duplicate selected project(s): {duplicates}")
        unknown = sorted(set(requested_projects) - set(projects))
        if unknown:
            raise ValueError(f"unknown selected project(s): {unknown}")
        requested = set(requested_projects)
        selected_projects = [project for project in projects if project in requested]
    compiler_path, flags_path, constraints_path = compiler_configuration(args.compiler, recorder)
    flags = read_flags(flags_path)
    constraints = parse_constraints(str(constraints_path))

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / f"{args.compiler}-dual-metric-observations.jsonl"
    baselines, observations = load_raw(raw_path)

    if args.build_only:
        build_training_files(
            args.compiler, folds, observations, args.sequences_per_project,
            output_dir, require_complete=True,
        )
        return 0

    print(
        f"compiler={args.compiler} compiler_path={compiler_path} flags={len(flags)} "
        f"projects={len(selected_projects)}/77 candidates_per_project={args.sequences_per_project}"
    )
    for project_number, project in enumerate(selected_projects, 1):
        print(f"PROJECT {project_number}/{len(selected_projects)} {project}")
        baseline_record = baselines.get(project)
        if baseline_record is None:
            values = measure_baselines(project, compiler_path, args.baseline_time_repeats)
            baseline_record = {
                "kind": "baseline",
                "compiler": args.compiler,
                "project": project,
                "time": values["time"],
                "size": values["size"],
            }
            append_jsonl(raw_path, baseline_record)
            baselines[project] = baseline_record
        baseline_values = {
            "time": float(baseline_record["time"]),
            "size": float(baseline_record["size"]),
        }

        candidates = generate_candidates(
            args.compiler, project, args.sequences_per_project, args.seed,
            flags, constraints,
        )
        for index, seq in enumerate(candidates):
            key = (project, index)
            if key in observations:
                continue
            measured = measure_candidate(
                project, seq, flags, compiler_path, baseline_values,
                args.candidate_time_repeats,
            )
            record = {
                "kind": "observation",
                "compiler": args.compiler,
                "project": project,
                "candidate_index": index,
                "sequence": seq,
                **measured,
            }
            append_jsonl(raw_path, record)
            observations[key] = record
            print(
                f"  candidate={index + 1}/{args.sequences_per_project} "
                f"time_ratio={record['time_ratio']} size_ratio={record['size_ratio']} "
                f"elapsed={record['elapsed_seconds']:.1f}s"
            )

    if args.collect_only:
        print(
            f"COLLECTION COMPLETE projects={len(selected_projects)} "
            f"observations={len(observations)} raw={raw_path}"
        )
    else:
        build_training_files(
            args.compiler, folds, observations, args.sequences_per_project,
            output_dir, require_complete=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
