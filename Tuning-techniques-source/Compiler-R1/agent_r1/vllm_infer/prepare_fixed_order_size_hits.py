#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--flags-file", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    order = [
        line.strip()
        for line in Path(args.flags_file).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    hits = []
    for input_name in args.inputs:
        for line in Path(input_name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("strictly_better_than_oz"):
                hits.append(row)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in hits:
            chosen = set(row["best_pass_sequence"])
            fixed = [flag for flag in order if flag in chosen]
            result = dict(row)
            result["model_order_pass_sequence"] = row["best_pass_sequence"]
            result["best_pass_sequence"] = fixed
            result["fixed_order_source"] = args.flags_file
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"prepared {len(hits)} fixed-order size candidates")


if __name__ == "__main__":
    main()
