#!/usr/bin/env python3

import argparse
import ast
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI

from agent_r1.tool.tools.comiler_autotuning.instrcount_tool import InstrCountTool
from agent_r1.tool.tools.comiler_autotuning.raw_tool.get_instrcount import get_inst_count_obs
from agent_r1.vllm_infer.config import INSTRUCTION_FOLLOWING


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--api-base", default="http://localhost:8002/v1")
    parser.add_argument("--model", default="agent")
    parser.add_argument("--llvm-ir-dir", required=True)
    parser.add_argument("--llvm-tools-path", required=True)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--repetition-penalty", type=float, default=1.10)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--request-workers", type=int, default=10)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--opt-timeout", type=int, default=180)
    return parser.parse_args()


def _string_list(value):
    if not isinstance(value, list) or not value:
        return None
    result = [str(item).strip() for item in value]
    return result if all(result) else None


def extract_first_candidate(message):
    for call in message.tool_calls or []:
        if call.function.name != "instrcount":
            continue
        try:
            return _string_list(json.loads(call.function.arguments).get("optimization_flags"))
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    content = message.content or ""
    for match in re.finditer(r"\[[^\[\]]*\]", content, re.DOTALL):
        try:
            candidate = _string_list(ast.literal_eval(match.group(0)))
        except (ValueError, SyntaxError):
            continue
        if candidate and all(item.startswith("-") for item in candidate):
            return candidate
    return None


def strict_instrcount(ll_code, flags, llvm_tools_path, timeout):
    opt_path = str(Path(llvm_tools_path) / "opt")
    try:
        result = subprocess.run(
            [opt_path, *flags, "-S"], input=ll_code, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            timeout=timeout,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return get_inst_count_obs(result.stdout, "llvm-10.0.0")


def main():
    args = parse_args()
    client = OpenAI(api_key="EMPTY", base_url=args.api_base)
    tool_schema = InstrCountTool(metric_type="size").get_description()
    frame = pd.read_parquet(args.input_file)
    target = Path(args.output_jsonl)
    target.parent.mkdir(parents=True, exist_ok=True)

    completed = set()
    if target.exists():
        for line in target.read_text().splitlines():
            if line.strip():
                completed.add(json.loads(line)["filename"])

    processed_this_run = 0
    for row_index, row in frame.iterrows():
        if args.max_records is not None and processed_this_run >= args.max_records:
            break
        filename = row["reward_model"]["ground_truth"]
        if filename in completed:
            continue
        prompt = next(item["content"] for item in row["prompt"] if item["role"] == "user")
        ll_path = Path(args.llvm_ir_dir) / filename
        ll_code = ll_path.read_text()
        started = time.perf_counter()
        def request_one(_sample_index):
            for attempt in range(3):
                try:
                    response = client.chat.completions.create(
                        model=args.model,
                        messages=[{"role": "user", "content": INSTRUCTION_FOLLOWING + "Question: " + prompt}],
                        tools=[tool_schema],
                        temperature=args.temperature,
                        top_p=args.top_p,
                        max_tokens=args.max_tokens,
                        extra_body={"repetition_penalty": args.repetition_penalty},
                    )
                    return response.choices[0].message
                except Exception:
                    if attempt == 2:
                        return None
                    time.sleep(attempt + 1)

        messages = []
        with ThreadPoolExecutor(max_workers=min(args.request_workers, args.samples)) as executor:
            futures = [executor.submit(request_one, index) for index in range(args.samples)]
            for future in as_completed(futures):
                message = future.result()
                if message is not None:
                    messages.append(message)
        inference_seconds = time.perf_counter() - started
        candidates = []
        for message in messages:
            flags = extract_first_candidate(message)
            if flags and flags not in candidates:
                candidates.append(flags)

        baseline = strict_instrcount(ll_code, ["-Oz"], args.llvm_tools_path, args.opt_timeout)

        def measure(flags):
            try:
                return flags, strict_instrcount(ll_code, flags, args.llvm_tools_path, args.opt_timeout)
            except Exception:
                return flags, None

        measured = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(measure, flags) for flags in candidates]
            for future in as_completed(futures):
                flags, count = future.result()
                if count is not None and count > 0:
                    measured.append((count, flags))
        measured.sort(key=lambda item: item[0])
        direct_best_count, direct_best_flags = measured[0] if measured else (None, None)
        if baseline is None:
            best_count, best_flags = None, None
        elif direct_best_count is not None and direct_best_count < baseline:
            best_count, best_flags = direct_best_count, direct_best_flags
        else:
            best_count, best_flags = baseline, ["-Oz"]
        ratio = float(baseline) / float(best_count) if best_count is not None else None
        record = {
            "filename": filename,
            "row_index": int(row_index),
            "samples_requested": args.samples,
            "responses_received": len(messages),
            "candidates_parsed": len(candidates),
            "candidates_measured": len(measured),
            "inference_seconds": inference_seconds,
            "baseline_oz_instruction_count": int(baseline) if baseline is not None else None,
            "baseline_measurement_valid": baseline is not None,
            "best_instruction_count": int(best_count) if best_count is not None else None,
            "direct_best_instruction_count": int(direct_best_count) if direct_best_count is not None else None,
            "direct_best_pass_sequence": direct_best_flags,
            "ratio_oz_over_candidate": ratio,
            "improvement_pct": (1.0 - 1.0 / ratio) * 100.0 if ratio is not None else None,
            "strictly_better_than_oz": ratio is not None and ratio > 1.0,
            "best_pass_sequence": best_flags,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "ga_executed": False,
        }
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
        print(
            f"[{len(completed) + 1}/{len(frame)}] {filename} parsed={len(candidates)}/{args.samples} "
            f"ratio={ratio if ratio is not None else 'INVALID'} inference={inference_seconds:.3f}s",
            flush=True,
        )
        completed.add(filename)
        processed_this_run += 1


if __name__ == "__main__":
    main()
