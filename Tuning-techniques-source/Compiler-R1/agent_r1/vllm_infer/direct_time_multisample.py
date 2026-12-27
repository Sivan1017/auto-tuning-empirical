#!/usr/bin/env python3

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI

from agent_r1.tool.tools.comiler_autotuning.instrcount_tool import InstrCountTool
from agent_r1.vllm_infer.config import INSTRUCTION_FOLLOWING
from agent_r1.vllm_infer.direct_size_multisample import extract_first_candidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--api-base", default="http://localhost:8002/v1")
    parser.add_argument("--model", default="agent")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--request-workers", type=int, default=10)
    parser.add_argument("--max-records", type=int)
    args = parser.parse_args()

    frame = pd.read_parquet(args.input_file)
    target = Path(args.output_jsonl)
    target.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if target.exists():
        completed = {json.loads(line)["filename"] for line in target.read_text().splitlines() if line.strip()}
    client = OpenAI(api_key="EMPTY", base_url=args.api_base)
    tool = InstrCountTool(metric_type="time").get_description()
    done_now = 0
    for row_index, row in frame.iterrows():
        if args.max_records is not None and done_now >= args.max_records:
            break
        filename = row["reward_model"]["ground_truth"]
        if filename in completed:
            continue
        prompt = next(item["content"] for item in row["prompt"] if item["role"] == "user")
        messages = [{"role": "user", "content": INSTRUCTION_FOLLOWING + "Question: " + prompt}]

        def request_one(_):
            for attempt in range(3):
                try:
                    response = client.chat.completions.create(
                        model=args.model, messages=messages, tools=[tool],
                        temperature=args.temperature, top_p=args.top_p,
                        max_tokens=args.max_tokens,
                        extra_body={"repetition_penalty": args.repetition_penalty},
                    )
                    return response.choices[0].message
                except Exception:
                    if attempt == 2:
                        return None
                    time.sleep(attempt + 1)

        started = time.perf_counter()
        replies = []
        with ThreadPoolExecutor(max_workers=min(args.samples, args.request_workers)) as executor:
            futures = [executor.submit(request_one, index) for index in range(args.samples)]
            for future in as_completed(futures):
                message = future.result()
                if message is not None:
                    replies.append(message)
        inference_seconds = time.perf_counter() - started
        candidates = []
        for message in replies:
            flags = extract_first_candidate(message)
            if flags and flags not in candidates:
                candidates.append(flags)
        record = {
            "filename": filename, "row_index": int(row_index),
            "samples_requested": args.samples, "responses_received": len(replies),
            "candidates": candidates, "candidates_unique": len(candidates),
            "inference_seconds": inference_seconds,
            "temperature": args.temperature, "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "ga_executed": False, "tool_feedback_executed": False,
        }
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[{len(completed)+1}/{len(frame)}] {filename} "
              f"candidates={len(candidates)}/{args.samples} inference={inference_seconds:.3f}s", flush=True)
        completed.add(filename)
        done_now += 1


if __name__ == "__main__":
    main()
