#!/usr/bin/env python

import os
import sys
import json
import re
import argparse
import pandas as pd
import datasets
from tqdm import tqdm

from agent_r1.tool.tools.comiler_autotuning.raw_tool.get_autophase import get_autophase_obs


SOURCES = ["cbench", "cpu2017", "polybench", "others"]


def read_llvm_ir_file(path):
    try:
        with open(path, "r") as f:
            return f.read()
    except Exception as e:
        print(f"[warn] Failed to read {path}: {e}", file=sys.stderr)
        return None


def get_autophase_features_safe(ll_code):
    try:
        return get_autophase_obs(ll_code)
    except Exception as e:
        print(f"[warn] autophase failed: {e}", file=sys.stderr)
        return None


def build_prompt(filename, features_dict, metric_type="time"):
    if metric_type == "time":
        instruction_following = (
            "Act as a compiler optimization expert finding an optimal pass sequence for LLVM IR, "
            "aiming to reduce execution time compared to the -O3 baseline."
        )
        baseline_desc = "the default -O3 optimization"
        fallback_sequence = "['-O3']"
    else:
        instruction_following = (
            "Act as a compiler optimization expert finding an optimal pass sequence for LLVM IR, "
            "aiming to reduce the total instruction count compared to the -Oz baseline."
        )
        baseline_desc = "the default -Oz optimization"
        fallback_sequence = "['-Oz']"
    improvement_field = "improvement_over_baseline"

    formatted_features = json.dumps(features_dict, indent=2)
    features_text = (
        f"The LLVM IR code is represented by autophase features:\n"
        f"```json\n{formatted_features}\n```\n"
    )
    if metric_type == "size":
        features_text += f"\nInitial instruction count: {features_dict.get('TotalInsts', 'N/A')}\n"

    prompt = instruction_following + " \n"
    prompt += features_text
    prompt += (
        f"\nNote: When calling the 'instrcount' and 'find_best_pass_sequence' tools, "
        f"use the exact filename: {filename}"
    )
    prompt += f"""

Your task is to:

Evaluate the provided Initial Candidate Pass Sequence using the instrcount tool to determine its improvement compared to {baseline_desc}.
If the initial sequence provides a positive improvement ({improvement_field} > 0), recommend it as the final answer.
If the initial sequence does not provide a positive improvement ({improvement_field} <= 0), use the find_best_pass_sequence tool to search for a better sequence.
If the search finds a sequence with positive improvement (improvement_percentage > 0), recommend that sequence.
If the search tool fails to find a sequence with positive improvement, recommend the default {fallback_sequence} sequence as the safest option.
Present your reasoning step-by-step using <think> tags and tool interactions using <tool_call> and <tool_response> structure, concluding with the final recommended sequence in an <answer> tag.
"""
    return prompt


def process_source(ll_input_dir, source, idx_offset=0, metric_type="time"):
    src_dir = os.path.join(ll_input_dir, source)
    if not os.path.isdir(src_dir):
        print(f"[warn] Source dir not found: {src_dir}", file=sys.stderr)
        return []

    ll_files = sorted(f for f in os.listdir(src_dir) if f.endswith(".ll"))
    if source == "cpu2017":
        ll_files = [f for f in ll_files if not re.search(r"\.part\d+\.ll$", f)]
    print(f"[info] {source}: {len(ll_files)} .ll files")

    records = []
    for i, fname in enumerate(tqdm(ll_files, desc=f"  {source}")):
        ll_path = os.path.join(src_dir, fname)
        ll_code = read_llvm_ir_file(ll_path)
        if not ll_code:
            continue

        features = get_autophase_features_safe(ll_code)
        if features is None:
            continue

        rel_filename = f"{source}/{fname}"
        prompt = build_prompt(rel_filename, features, metric_type=metric_type)

        record = {
            "data_source": f"ll_input-{source}",
            "prompt": [{"role": "user", "content": prompt}],
            "ability": "compiler_autotuning",
            "reward_model": {"style": "rule", "ground_truth": rel_filename},
            "extra_info": {
                "split": "validation",
                "index": str(idx_offset + i),
                "pass_sequence": [],
                "overoz": 0.0,
                "validation_source": f"ll_input-{source}",
            },
        }
        records.append(record)

    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ll_input_dir",
        default="/data/ningran/auto-tuning-dataset/ll_input",
        help="ll_input 根目录(含 cbench/cpu2017/polybench/others 子目录)",
    )
    parser.add_argument(
        "--metric-type", choices=["size", "time"], default="time",
        help="Prompt objective/baseline. The 77-benchmark runtime workflow uses time/-O3.",
    )
    parser.add_argument(
        "--local_dir",
        default="./dataset/ll_input",
        help="parquet 输出目录",
    )
    args = parser.parse_args()

    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(local_dir, exist_ok=True)

    for source in SOURCES:
        records = process_source(args.ll_input_dir, source, metric_type=args.metric_type)
        if not records:
            print(f"[warn] {source}: no records, skip parquet")
            continue
        df = pd.DataFrame(records)
        ds = datasets.Dataset.from_pandas(df)
        out_path = os.path.join(local_dir, f"ll_input-{source}.parquet")
        ds.to_parquet(out_path)
        print(f"[ok] Wrote {len(records)} records → {out_path}")


if __name__ == "__main__":
    main()
