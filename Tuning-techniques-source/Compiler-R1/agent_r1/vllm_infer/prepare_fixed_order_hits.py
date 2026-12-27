#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--flags-file", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    best = {}
    for name in args.results:
        for line in Path(name).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("strictly_better_than_o3"):
                continue
            old = best.get(row["filename"])
            if old is None or row["speedup_ratio_o3_over_candidate"] > old["speedup_ratio_o3_over_candidate"]:
                best[row["filename"]] = row
    order = [line.strip() for line in Path(args.flags_file).read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for filename, row in best.items():
            chosen = set(row["best_pass_sequence"])
            fixed = [flag for flag in order if flag in chosen]
            stream.write(json.dumps({
                "filename": filename,
                "samples_requested": 1,
                "responses_received": 1,
                "candidates_unique": 1,
                "inference_seconds": 0.0,
                "candidates": [fixed],
                "original_model_order": row["best_pass_sequence"],
                "original_speedup_ratio": row["speedup_ratio_o3_over_candidate"],
                "fixed_order_source": args.flags_file,
            }, ensure_ascii=False) + "\n")
    print(f"prepared {len(best)} fixed-order candidates")


if __name__ == "__main__":
    main()
