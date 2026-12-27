#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequence-field", default="model_order_sequence")
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps({
                "filename": row["benchmark"],
                "samples_requested": 0,
                "responses_received": 0,
                "candidates_unique": 1,
                "inference_seconds": 0.0,
                "candidates": [row[args.sequence_field]],
                "source_size_ratio_oz_over_candidate": row["model_order_ratio"],
            }, ensure_ascii=False) + "\n")
    print(f"prepared {len(rows)} existing size winners; no inference or search")


if __name__ == "__main__":
    main()
