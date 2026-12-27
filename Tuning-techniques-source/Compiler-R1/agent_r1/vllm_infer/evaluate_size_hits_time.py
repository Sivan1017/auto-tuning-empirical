#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path

from agent_r1.vllm_infer.project_time_api import evaluate_project_time_vs_o3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequence-field", default="model_order_sequence")
    parser.add_argument("--size-ratio-field", default="model_order_ratio")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    source = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if target.exists():
        completed = {
            json.loads(line)["filename"]
            for line in target.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    for index, row in enumerate(source, 1):
        filename = row.get("benchmark", row.get("filename"))
        if filename in completed:
            continue
        sequence = row[args.sequence_field]
        started = time.perf_counter()
        record = {
            "filename": filename,
            "size_baseline": "-Oz",
            "size_ratio_oz_over_candidate": row[args.size_ratio_field],
            "pass_sequence": sequence,
            "time_baseline": "-O3",
            "warmups": args.warmups,
            "timed_runs": args.runs,
            "ga_executed": False,
            "model_inference_executed": False,
        }
        try:
            result = evaluate_project_time_vs_o3(
                filename,
                sequence,
                warmups=args.warmups,
                timed_runs=args.runs,
                timeout=args.timeout,
            )
            ratio = 1.0 / (1.0 - result["improvement_vs_o3"])
            record.update({
                "status": "success",
                "project": result["project"],
                "time_ratio_o3_over_candidate": ratio,
                "time_improvement_pct": result["improvement_vs_o3_pct"],
                "strictly_better_than_o3": ratio > 1.0,
                "baseline_run": result["baseline"]["run"],
                "candidate_run": result["candidate"]["run"],
                "correctness": result["correctness"],
            })
        except Exception as exc:
            record.update({
                "status": "failed",
                "error": str(exc),
                "strictly_better_than_o3": False,
            })
        record["evaluation_seconds"] = time.perf_counter() - started
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"[{index}/{len(source)}] {filename}: {record['status']} "
            f"size_ratio={record['size_ratio_oz_over_candidate']:.6f} "
            f"time_ratio={record.get('time_ratio_o3_over_candidate')} "
            f"eval={record['evaluation_seconds']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
