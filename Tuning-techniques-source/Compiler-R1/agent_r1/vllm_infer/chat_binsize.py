#!/usr/bin/env python3

import argparse
import json
import os
import sys
import time
import pandas as pd
from openai import OpenAI

from agent_r1.tool import ToolEnv
from agent_r1.tool.tools import _default_tools
from agent_r1.tool.tools.comiler_autotuning.instrcount_tool import InstrCountTool
from agent_r1.tool.tool_base import Tool
import agent_r1.vllm_infer.config as default_config

from agent_r1.vllm_infer.chat import (
    COLORS,
    MAX_ROW_RETRIES,
    ROW_RETRY_DELAY,
    MAX_INTERACTION_ATTEMPTS,
    _TeeStream,
    _sanitize_for_filename,
    read_llvm_ir_file,
    load_custom_config,
    get_model_response,
    extract_answer_passes,
    process_tool_calls,
)

from agent_r1.vllm_infer import binsize_api

_PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)


class DisabledGATool(Tool):

    def __init__(self):
        super().__init__(
            "find_best_pass_sequence",
            "GA search is disabled for this direct-model evaluation. Calling this tool "
            "returns no candidate; finish with -Oz when the direct candidate is not better.",
            {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": [],
            },
        )

    def execute(self, args):
        return json.dumps({
            "status": "disabled",
            "reason": "GA search is disabled for this evaluation",
            "best_pass_sequence": ["-Oz"],
            "improvement_percentage": 0.0,
        })

    def calculate_reward(self, args, result):
        return 0.0


def parse_args():
    parser = argparse.ArgumentParser(
        description='ll_input binary-size (text section vs -Oz) evaluation via real C-level compilation.'
    )
    parser.add_argument('--input-file', type=str, required=True, help='Path to the input Parquet file')
    parser.add_argument('--llvm-ir-dir', type=str,
                        default=os.path.join(_PROJECT_ROOT, 'examples/data_preprocess/llvmir_datasets/'),
                        help='Base directory containing the LLVM IR files (used to build the prompt / read IR)')
    parser.add_argument('--llvm-tools-path', type=str,
                        default=os.path.join(_PROJECT_ROOT, 'agent_r1/tool/tools/comiler_autotuning/raw_tool/'),
                        help='Path to LLVM tools directory (for the in-inference instrcount tool)')
    parser.add_argument('--env', type=str, default=default_config.ENV, help='Environment for tool selection')
    parser.add_argument('--api-key', type=str, default=default_config.OPENAI_API_KEY, help='OpenAI API key')
    parser.add_argument('--api-base', type=str, default=default_config.OPENAI_API_BASE, help='OpenAI API base URL')
    parser.add_argument('--model', type=str, default=default_config.MODEL_NAME, help='Model name for inference')
    parser.add_argument('--temperature', type=float, default=default_config.TEMPERATURE, help='Temperature')
    parser.add_argument('--top-p', type=float, default=default_config.TOP_P, help='Top-p')
    parser.add_argument('--max-tokens', type=int, default=default_config.MAX_TOKENS, help='Max tokens')
    parser.add_argument('--repetition-penalty', type=float, default=default_config.REPETITION_PENALTY, help='Repetition penalty')
    parser.add_argument('--config', type=str, default=None, help='Path to custom config file')
    parser.add_argument('--no-color', action='store_true', help='Disable colored output')
    parser.add_argument('--per_record_log_dir', type=str, default='',
                        help='Directory to write per-record .log files (one per program). Empty = disabled.')
    parser.add_argument('--disable-ga', action='store_true',
                        help='Expose only instrcount; never register or execute the GA tool.')
    parser.add_argument('--result-jsonl', type=str, default='',
                        help='Append one auditable result per record to this JSONL file.')
    parser.add_argument('--row-retries', type=int, default=0,
                        help='Retries after a failed evaluation; direct evaluation defaults to zero.')
    return parser.parse_args()


def main():
    args = parse_args()
    use_colors = not args.no_color
    if args.no_color:
        for key in COLORS:
            COLORS[key] = ""

    config = default_config
    if args.config:
        try:
            config = load_custom_config(args.config)
            print(f"{COLORS['info']}Info: Loaded custom config.{COLORS['reset']}")
        except Exception as e:
            print(f"{COLORS['error']}Error loading config: {e}. Using defaults.{COLORS['reset']}")

    ENV = args.env
    OPENAI_API_KEY = args.api_key
    OPENAI_API_BASE = args.api_base
    MODEL_NAME = args.model
    TEMPERATURE = args.temperature
    TOP_P = args.top_p
    MAX_TOKENS = args.max_tokens
    REPETITION_PENALTY = args.repetition_penalty
    INSTRUCTION_FOLLOWING = config.INSTRUCTION_FOLLOWING
    LLVM_IR_DIR = args.llvm_ir_dir
    PER_RECORD_LOG_DIR = args.per_record_log_dir or None
    if PER_RECORD_LOG_DIR:
        os.makedirs(PER_RECORD_LOG_DIR, exist_ok=True)
        print(f"{COLORS['info']}Info: per-record logs → {PER_RECORD_LOG_DIR}{COLORS['reset']}")

    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_API_BASE)

    try:
        tools = ([DisabledGATool(), InstrCountTool(metric_type='size')]
                 if args.disable_ga else _default_tools(ENV, metric_type='size'))
        env = ToolEnv(tools=tools)
        if not isinstance(env.tool_desc, list) or not all(
            isinstance(t, dict) and t.get("type") == "function" and "function" in t for t in env.tool_desc
        ):
            print(f"{COLORS['error']}Error: ToolEnv format check failed.{COLORS['reset']}")
            sys.exit(1)
    except Exception as e:
        print(f"{COLORS['error']}Error initializing ToolEnv: {e}.{COLORS['reset']}")
        sys.exit(1)

    print(f"{COLORS['info']}Info: Processing file: {args.input_file}{COLORS['reset']}")
    print(f"{COLORS['info']}Info: Metric = binary text-section size vs -Oz (real C-level compile + llvm-size){COLORS['reset']}")
    print(f"{COLORS['info']}Info: GA enabled = {not args.disable_ga}{COLORS['reset']}")
    result_jsonl = args.result_jsonl or None
    if result_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(result_jsonl)), exist_ok=True)
    try:
        df = pd.read_parquet(args.input_file)
        print(f"{COLORS['info']}Info: Loaded {len(df)} records.{COLORS['reset']}")
    except Exception as e:
        print(f"{COLORS['error']}Error loading Parquet: {e}{COLORS['reset']}")
        sys.exit(1)

    improvement_scores = []
    processed_count = 0
    error_count = 0

    batch_start_time = time.time()

    for index, row in df.iterrows():
        processed_count += 1
        record_start_time = time.time()

        _per_record_fh = None
        _saved_stdout = None
        try:
            tmp_filename_hint = str(row.get('reward_model', {}).get('ground_truth', f'idx_{index}'))
        except Exception:
            tmp_filename_hint = f'idx_{index}'

        if PER_RECORD_LOG_DIR:
            safe_name = _sanitize_for_filename(tmp_filename_hint)
            per_record_path = os.path.join(PER_RECORD_LOG_DIR, f"record_{index:03d}_{safe_name}.log")
            try:
                _per_record_fh = open(per_record_path, 'w', encoding='utf-8')
                _saved_stdout = sys.stdout
                sys.stdout = _TeeStream(_saved_stdout, _per_record_fh)
            except Exception as e:
                print(f"{COLORS['warning']}Warning: cannot open per-record log {per_record_path}: {e}{COLORS['reset']}")
                _per_record_fh = None
                _saved_stdout = None

        print(f"\n--- Record {index+1}/{len(df)} ---")

        final_prompt, filename, ll_code = None, None, None
        try:
            user_prompt = next((msg['content'] for msg in row['prompt'] if msg['role'] == 'user'), None)
            filename = row['reward_model']['ground_truth']
            if not user_prompt or not filename:
                raise ValueError("Missing prompt or filename")
            final_prompt = INSTRUCTION_FOLLOWING + "Question: " + user_prompt
            file_path = os.path.join(LLVM_IR_DIR, filename)
            ll_code = read_llvm_ir_file(file_path)
            if ll_code is None:
                raise ValueError(f"Failed to read LLVM IR: {filename}")
        except Exception as e:
            print(f"{COLORS['warning']}Warning: Initial data extraction/read failed for row {index}: {e}. Skipping.{COLORS['reset']}")
            error_count += 1
            if _per_record_fh is not None:
                if _saved_stdout is not None:
                    sys.stdout = _saved_stdout
                _per_record_fh.close()
            continue

        current_row_retries = 0
        processing_successful = False
        final_score = None

        while current_row_retries <= args.row_retries and not processing_successful:
            if current_row_retries > 0:
                print(f"{COLORS['retry']}Retrying record {index+1} (Attempt {current_row_retries + 1}/{args.row_retries + 1})...{COLORS['reset']}")
                time.sleep(ROW_RETRY_DELAY)

            messages = [{"role": "user", "content": final_prompt}]
            inference_started = time.perf_counter()
            final_response_content = None
            interaction_failed = False
            flags_to_use = None

            interaction_attempts = 0
            while interaction_attempts < MAX_INTERACTION_ATTEMPTS:
                interaction_attempts += 1
                response = get_model_response(client, MODEL_NAME, messages, env, TEMPERATURE, TOP_P, MAX_TOKENS, REPETITION_PENALTY)
                if response is None or not response.choices:
                    print(f"{COLORS['warning']}Warning: Model interaction failed (API error).{COLORS['reset']}")
                    interaction_failed = True
                    break
                response_message = response.choices[0].message
                had_tool_calls = process_tool_calls(response_message, messages, env, use_colors)
                if not had_tool_calls:
                    final_response_content = response_message.content
                    break

            if interaction_failed:
                print(f"{COLORS['warning']}Warning: Using -Oz flags due to interaction failure.{COLORS['reset']}")
                flags_to_use = ["-Oz"]
            elif interaction_attempts == MAX_INTERACTION_ATTEMPTS and final_response_content is None:
                print(f"{COLORS['warning']}Warning: Using -Oz flags due to max interaction attempts.{COLORS['reset']}")
                flags_to_use = ["-Oz"]
            elif final_response_content is not None:
                extracted_flags = extract_answer_passes(final_response_content)
                if extracted_flags is None:
                    print(f"{COLORS['warning']}Warning: Using -Oz flags due to extraction failure. Resp:\n{final_response_content[:200]}...{COLORS['reset']}")
                    flags_to_use = ["-Oz"]
                else:
                    flags_to_use = extracted_flags
                    print(f"{COLORS['info']}Info: Extracted flags: {flags_to_use}{COLORS['reset']}")
            else:
                print(f"{COLORS['warning']}Warning: Interaction ended unexpectedly. Using -Oz flags.{COLORS['reset']}")
                flags_to_use = ["-Oz"]

            inference_sec = time.perf_counter() - inference_started
            try:
                size_result = binsize_api.evaluate_binsize_over_oz(filename, flags_to_use)
                score = None if size_result is None else size_result["improvement_fraction"]
            except Exception as e:
                print(f"{COLORS['warning']}Warning: binsize evaluation raised: {e}{COLORS['reset']}")
                score = None

            if score is not None:
                elapsed_sec = time.time() - record_start_time
                pct = score * 100.0
                print(f"{COLORS['success']}"
                      f"Success: Record {index+1}/{len(df)} | "
                      f"file={filename} | "
                      f"flags_count={len(flags_to_use)} | "
                      f"binsize_vs_-Oz={pct:+.3f}% | "
                      f"elapsed={elapsed_sec:.1f}s"
                      f"{COLORS['reset']}")
                print(f"{COLORS['success']}Record {index+1} OverOz = {score:.6f}{COLORS['reset']}")
                if result_jsonl:
                    result_record = dict(size_result)
                    result_record.update({
                        "dataset_file": os.path.abspath(args.input_file),
                        "row_index": int(index),
                        "filename": filename,
                        "inference_seconds": inference_sec,
                        "total_seconds": elapsed_sec,
                        "strictly_better_than_oz": bool(
                            size_result["size_ratio_oz_over_candidate"] > 1.0
                        ),
                        "ga_disabled": bool(args.disable_ga),
                    })
                    with open(result_jsonl, 'a', encoding='utf-8') as result_stream:
                        result_stream.write(json.dumps(result_record, ensure_ascii=False) + "\n")
                        result_stream.flush()
                final_score = score
                processing_successful = True
                break
            else:
                print(f"{COLORS['warning']}Warning: binsize calculation failed for flags {flags_to_use} (Attempt {current_row_retries + 1}).{COLORS['reset']}")
                current_row_retries += 1

        if processing_successful and final_score is not None:
            improvement_scores.append(final_score)
        else:
            elapsed_sec = time.time() - record_start_time
            print(f"{COLORS['error']}"
                  f"Failed : Record {index+1}/{len(df)} | "
                  f"file={filename} | "
                  f"after {args.row_retries + 1} attempt(s) | "
                  f"elapsed={elapsed_sec:.1f}s | "
                  f"excluded from average"
                  f"{COLORS['reset']}")
            error_count += 1
            if result_jsonl:
                with open(result_jsonl, 'a', encoding='utf-8') as result_stream:
                    result_stream.write(json.dumps({
                        "status": "failed",
                        "dataset_file": os.path.abspath(args.input_file),
                        "row_index": int(index),
                        "filename": filename,
                        "total_seconds": elapsed_sec,
                        "strictly_better_than_oz": False,
                        "ga_disabled": bool(args.disable_ga),
                    }, ensure_ascii=False) + "\n")
                    result_stream.flush()

        if _per_record_fh is not None:
            try:
                sys.stdout.flush()
            except Exception:
                pass
            if _saved_stdout is not None:
                sys.stdout = _saved_stdout
            try:
                _per_record_fh.close()
            except Exception:
                pass

    batch_elapsed = time.time() - batch_start_time
    print("\n" + "=" * 50)
    print("Batch Processing Summary (binary text-size vs -Oz)")
    print("=" * 50)
    print(f"Total records attempted: {processed_count}")
    print(f"Records included in Average OverOz: {len(improvement_scores)}")
    print(f"Records finally failed (excluded from avg): {error_count}")
    print(f"Total wall time: {batch_elapsed:.1f}s ({batch_elapsed/60:.1f} min); "
          f"avg {batch_elapsed/max(processed_count,1):.1f}s/record")

    if improvement_scores:
        average = sum(improvement_scores) / len(improvement_scores)
        print(f"{COLORS['success']}Average OverOz Score (for included records): {average:.6f}{COLORS['reset']}")
        print(f"{COLORS['success']}  → binary text-size reduction vs -Oz: {average*100:+.3f}%{COLORS['reset']}")
    else:
        print(f"{COLORS['warning']}Warning: No valid scores were calculated for any record.{COLORS['reset']}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProcessing interrupted.")
        sys.exit(0)
    except Exception as e:
        print(f"\n{COLORS['error']}An unexpected critical error occurred: {e}{COLORS['reset']}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
