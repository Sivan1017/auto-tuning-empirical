#!/usr/bin/env python3

import argparse
import json
import os
import time
from pathlib import Path

from agent_r1.vllm_infer import binsize_api
from agent_r1.vllm_infer.project_time_api import normalize_candidate_flags


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []
    for input_name in args.inputs:
        with open(input_name, encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    hits = [row for row in rows if row.get("strictly_better_than_oz")]
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if target.exists():
        with target.open(encoding="utf-8") as stream:
            completed = {json.loads(line)["filename"] for line in stream if line.strip()}

    paths = binsize_api.AbsolutePathRecorder()
    clang = paths.to_tune_clang_path
    for index, source in enumerate(hits, 1):
        filename = source["filename"]
        if filename in completed:
            continue
        started = time.perf_counter()
        record = {
            "filename": filename,
            "ir_ratio_oz_over_candidate": source["ratio_oz_over_candidate"],
            "candidate_flags": source["best_pass_sequence"],
        }
        try:
            project = binsize_api._filename_to_project(filename)
            if project is None:
                raise RuntimeError("filename cannot be mapped to a project")
            flags = normalize_candidate_flags(source["best_pass_sequence"])
            executable = Path(paths.project_name_to_exepath[project])

            if binsize_api.compileProject(project, binsize_api._BINSIZE_BASELINE, clang) is False:
                raise RuntimeError("baseline -Oz build failed")
            baseline_text = binsize_api.getCodeSize(project)
            if baseline_text is False or not executable.is_file():
                raise RuntimeError("baseline size measurement failed")
            baseline_file = executable.stat().st_size

            candidate_arg = " ".join(binsize_api._normalize_flags_for_opt(flags))
            if binsize_api.compileProject(project, candidate_arg, clang) is False:
                raise RuntimeError("candidate build failed")
            candidate_text = binsize_api.getCodeSize(project)
            if candidate_text is False or not executable.is_file():
                raise RuntimeError("candidate size measurement failed")
            candidate_file = executable.stat().st_size

            record.update({
                "status": "success",
                "project": project,
                "baseline_text_size": int(baseline_text),
                "candidate_text_size": int(candidate_text),
                "text_ratio_oz_over_candidate": baseline_text / candidate_text,
                "text_reduction_pct": (baseline_text - candidate_text) / baseline_text * 100,
                "baseline_file_size": int(baseline_file),
                "candidate_file_size": int(candidate_file),
                "file_ratio_oz_over_candidate": baseline_file / candidate_file,
                "file_reduction_pct": (baseline_file - candidate_file) / baseline_file * 100,
            })
        except Exception as exc:
            record.update({"status": "failed", "error": str(exc)})
        record["evaluation_seconds"] = time.perf_counter() - started
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[{index}/{len(hits)}] {filename}: {record['status']} "
              f"text_ratio={record.get('text_ratio_oz_over_candidate')} "
              f"file_ratio={record.get('file_ratio_oz_over_candidate')}", flush=True)


if __name__ == "__main__":
    main()
