#!/usr/bin/env python3

import argparse
import json
import importlib
import os
import sys
import re
import pandas as pd
import ast
import time

from openai import OpenAI, APIError, APITimeoutError, APIConnectionError, RateLimitError
from typing import List, Optional, Dict

from agent_r1.tool import ToolEnv
from agent_r1.tool.tools import _default_tools
from agent_r1.tool.tools.comiler_autotuning.raw_tool.get_instrcount import get_instrcount
from agent_r1.tool.tools.comiler_autotuning.raw_tool.metric import get_improvement_over_baseline
import agent_r1.vllm_infer.config as default_config

_PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

MAX_ROW_RETRIES = 10
ROW_RETRY_DELAY = 60
MAX_API_RETRIES_INTERNAL = 10
API_RETRY_DELAY_INTERNAL = 60
MAX_INTERACTION_ATTEMPTS = 10

COLORS = {
    "info": "\033[1;34m",
    "success": "\033[1;32m",
    "warning": "\033[1;33m",
    "error": "\033[1;31m",
    "retry": "\033[1;36m",
    "reset": "\033[0m",
    "user": "\033[1;34m",
    "assistant": "\033[1;32m",
    "tool": "\033[1;33m",
    "tool_call": "\033[1;35m",
    "bg_user": "\033[44m",
    "bg_assistant": "\033[42m",
    "bg_tool": "\033[43m",
    "bg_tool_call": "\033[45m",
}


def get_overOz(ll_code: Optional[str], opt_flags: List[str], llvm_tools_path: Optional[str] = None) -> Optional[float]:
    if ll_code is None:
        return None
    if not isinstance(opt_flags, list):
        return None
    if not all(isinstance(f, str) for f in opt_flags):
        return None

    try:
        valid_opt_flags = [flag for flag in opt_flags if flag]

        ic_value_result = get_instrcount(ll_code, valid_opt_flags, llvm_tools_path=llvm_tools_path)
        oz_value_result = get_instrcount(ll_code, ["-Oz"], llvm_tools_path=llvm_tools_path)

        if oz_value_result is None or ic_value_result is None:
            return None

        ic_value = ic_value_result.get('ic') if isinstance(ic_value_result, dict) else ic_value_result
        oz_value = oz_value_result.get('ic') if isinstance(oz_value_result, dict) else oz_value_result

        if oz_value is None or ic_value is None:
            return None

        try:
            oz_value = float(oz_value)
            ic_value = float(ic_value)
        except (ValueError, TypeError):
            return None

        if oz_value == 0:
            return None

        overoz = (oz_value - ic_value) / oz_value
        return overoz
    except Exception:
        return None


def read_llvm_ir_file(file_path: str) -> Optional[str]:
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    except Exception:
        return None


class _TeeStream:

    def __init__(self, *streams):
        self._streams = streams

    def write(self, s):
        for st in self._streams:
            try:
                st.write(s)
            except Exception:
                pass

    def flush(self):
        for st in self._streams:
            try:
                st.flush()
            except Exception:
                pass

    def isatty(self):
        try:
            return self._streams[0].isatty()
        except Exception:
            return False


def _sanitize_for_filename(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]', '_', s)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run batch inference on Parquet data and calculate OverOz.'
    )

    parser.add_argument('--input-file', type=str, required=True,
                        help='Path to the input Parquet file')

    parser.add_argument('--llvm-ir-dir', type=str,
                        default=os.path.join(_PROJECT_ROOT, 'examples/data_preprocess/llvmir_datasets/'),
                        help='Base directory containing the LLVM IR files')
    parser.add_argument('--llvm-tools-path', type=str,
                        default=os.path.join(_PROJECT_ROOT, 'agent_r1/tool/tools/comiler_autotuning/raw_tool/'),
                        help='Path to LLVM tools directory')

    parser.add_argument('--env', type=str, default=default_config.ENV,
                        help='Environment for tool selection')
    parser.add_argument('--api-key', type=str, default=default_config.OPENAI_API_KEY,
                        help='OpenAI API key (vLLM 不验证 key，随便填)')
    parser.add_argument('--api-base', type=str, default=default_config.OPENAI_API_BASE,
                        help='OpenAI API base URL（指向 vLLM 服务地址，如 http://localhost:8000/v1）')
    parser.add_argument('--model', type=str, default=default_config.MODEL_NAME,
                        help='Model name for inference（与 vLLM --served-model-name 一致）')

    parser.add_argument('--temperature', type=float, default=default_config.TEMPERATURE,
                        help='Temperature for sampling（0=贪心，>0=有随机性）')
    parser.add_argument('--top-p', type=float, default=default_config.TOP_P,
                        help='Top-p for nucleus sampling（与 temperature 配合使用）')
    parser.add_argument('--max-tokens', type=int, default=default_config.MAX_TOKENS,
                        help='Maximum number of tokens to generate')
    parser.add_argument('--repetition-penalty', type=float, default=default_config.REPETITION_PENALTY,
                        help='Repetition penalty（>1 惩罚重复 token）')

    parser.add_argument('--config', type=str, default=None,
                        help='Path to custom config file')

    parser.add_argument('--no-color', action='store_true',
                        help='Disable colored output（在不支持 ANSI 的终端中使用）')

    parser.add_argument('--metric_type', type=str, default='size',
                        choices=['size', 'time'],
                        help='"size": instruction count vs -Oz. "time": execution time vs -O3.')
    parser.add_argument('--project-time-final', action='store_true',
                        help='Score final flags by rebuilding/running the original benchmark project vs -O3.')
    parser.add_argument('--project-time-warmups', type=int, default=1)
    parser.add_argument('--project-time-runs', type=int, default=5)
    parser.add_argument('--project-time-timeout', type=int, default=300)
    parser.add_argument('--project-audit-dir', type=str, default='')
    parser.add_argument('--record-index', type=int, action='append', default=None,
                        help='Only process these zero-based parquet row indices; may be repeated.')

    parser.add_argument('--per_record_log_dir', type=str, default='',
                        help='Directory to write per-record .log files. Empty = disabled.')

    return parser.parse_args()


def load_custom_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    spec = importlib.util.spec_from_file_location("custom_config", config_path)
    custom_config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(custom_config)
    return custom_config


def get_model_response(client, model_name, messages, env, temperature, top_p, max_tokens, repetition_penalty):
    last_exception = None
    for attempt in range(MAX_API_RETRIES_INTERNAL + 1):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=env.tool_desc,
                tool_choice="auto",
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                extra_body={"repetition_penalty": repetition_penalty},
                stop=["</tool_call>"]
            )
            return response

        except (APIError, APITimeoutError, APIConnectionError, RateLimitError) as e:
            last_exception = e
            if attempt < MAX_API_RETRIES_INTERNAL:
                time.sleep(API_RETRY_DELAY_INTERNAL)
        except Exception as e:
            last_exception = e
            break

    return None


def extract_answer_passes(response_content: Optional[str]) -> Optional[List[str]]:
    if response_content is None:
        return None

    answer_match = re.search(r"<answer>(.*?)</answer>", response_content, re.DOTALL | re.IGNORECASE)
    if not answer_match:
        return None

    content_within_answer_tags = answer_match.group(1).strip()

    if not content_within_answer_tags:
        return None

    list_matches = list(re.finditer(r"(\[.*?\])", content_within_answer_tags, re.DOTALL))

    if not list_matches:
        return None

    for list_match in reversed(list_matches):
        list_str_candidate = list_match.group(1)

        try:
            if not (list_str_candidate.count("'") >= 2 or list_str_candidate.count('"') >= 2):
                if list_str_candidate.strip() != "[]":
                    continue

            pass_list = ast.literal_eval(list_str_candidate)

            if isinstance(pass_list, list):
                processed_list = []
                valid_list = True
                for item in pass_list:
                    if isinstance(item, str):
                        stripped_item = item.strip()
                        if stripped_item:
                            processed_list.append(stripped_item)
                    else:
                        valid_list = False
                        break

                if valid_list:
                    return processed_list

        except (ValueError, SyntaxError):
            continue

    return None


def process_tool_calls(response_message, messages, env, use_colors=True):
    assistant_message = {
        "role": "assistant",
        "content": response_message.content
    }

    if response_message.tool_calls:
        assistant_message["tool_calls"] = [
            {
                "id": tool_call.id,
                "type": tool_call.type,
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments
                }
            }
            for tool_call in response_message.tool_calls
        ]

    messages.append(assistant_message)

    if use_colors:
        print(f"\n{COLORS['bg_assistant']} Assistant {COLORS['reset']} "
              f"{COLORS['assistant']}{response_message.content}{COLORS['reset']}")
    else:
        print(f"\nAssistant: {response_message.content}")

    if response_message.tool_calls:
        for tool_call in response_message.tool_calls:
            try:
                args_dict = json.loads(tool_call.function.arguments)
                formatted_args = json.dumps(args_dict, indent=2)
            except json.JSONDecodeError:
                formatted_args = tool_call.function.arguments

            if use_colors:
                print(f"\n{COLORS['bg_tool_call']} Tool Call {COLORS['reset']} "
                      f"{COLORS['tool_call']}Function: {tool_call.function.name}{COLORS['reset']}")
                print(f"{COLORS['tool_call']}Arguments:{COLORS['reset']}\n{formatted_args}")
            else:
                print(f"\n[Tool Call] Function: {tool_call.function.name}")
                print(f"Arguments:\n{formatted_args}")

            result = env.tool_map[tool_call.function.name].execute(
                json.loads(tool_call.function.arguments)
            )

            if use_colors:
                print(f"\n{COLORS['bg_tool']} Tool {COLORS['reset']} "
                      f"{COLORS['tool']}{result}{COLORS['reset']}")
            else:
                print(f"\nTool: {result}")

            messages.append({
                "role": "tool",
                "content": result,
                "tool_call_id": tool_call.id
            })

        return True
    else:
        return False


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
    LLVM_TOOLS_PATH = args.llvm_tools_path
    METRIC_TYPE = args.metric_type
    PROJECT_TIME_FINAL = args.project_time_final
    if PROJECT_TIME_FINAL and METRIC_TYPE != "time":
        raise ValueError("--project-time-final requires --metric_type time")
    FALLBACK_FLAGS = ["-O3"] if METRIC_TYPE == "time" else ["-Oz"]

    PER_RECORD_LOG_DIR = args.per_record_log_dir or None
    if PER_RECORD_LOG_DIR:
        os.makedirs(PER_RECORD_LOG_DIR, exist_ok=True)
        print(f"{COLORS['info']}Info: per-record logs → {PER_RECORD_LOG_DIR}{COLORS['reset']}")

    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_API_BASE)

    try:
        tools = _default_tools(ENV, metric_type=METRIC_TYPE)
        env = ToolEnv(tools=tools)
        if not isinstance(env.tool_desc, list) or not all(
            isinstance(t, dict) and t.get("type") == "function" and "function" in t
            for t in env.tool_desc
        ):
            print(f"{COLORS['error']}Error: ToolEnv format check failed.{COLORS['reset']}")
            sys.exit(1)
    except Exception as e:
        print(f"{COLORS['error']}Error initializing ToolEnv: {e}.{COLORS['reset']}")
        sys.exit(1)

    print(f"{COLORS['info']}Info: Processing file: {args.input_file}{COLORS['reset']}")

    try:
        df = pd.read_parquet(args.input_file)
        if args.record_index is not None:
            requested = list(dict.fromkeys(args.record_index))
            invalid = [index for index in requested if index < 0 or index >= len(df)]
            if invalid:
                raise IndexError(f"record indices outside [0, {len(df) - 1}]: {invalid}")
            df = df.iloc[requested]
        print(f"{COLORS['info']}Info: Loaded {len(df)} records.{COLORS['reset']}")
    except Exception as e:
        print(f"{COLORS['error']}Error loading Parquet: {e}{COLORS['reset']}")
        sys.exit(1)

    overoz_scores = []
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
            per_record_path = os.path.join(
                PER_RECORD_LOG_DIR, f"record_{index:03d}_{safe_name}.log"
            )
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
            user_prompt = next(
                (msg['content'] for msg in row['prompt'] if msg['role'] == 'user'),
                None
            )
            filename = row['reward_model']['ground_truth']

            if not user_prompt or not filename:
                raise ValueError("Missing prompt or filename")

            final_prompt = INSTRUCTION_FOLLOWING + "Question: " + user_prompt

            file_path = os.path.join(LLVM_IR_DIR, filename)
            ll_code = read_llvm_ir_file(file_path)

            if ll_code is None:
                raise ValueError(f"Failed to read LLVM IR: {filename}")

        except Exception as e:
            print(f"{COLORS['warning']}Warning: Initial data extraction/read failed for row {index}: {e}. Skipping permanently.{COLORS['reset']}")
            error_count += 1
            if _per_record_fh is not None:
                if _saved_stdout is not None:
                    sys.stdout = _saved_stdout
                try:
                    _per_record_fh.close()
                except Exception:
                    pass
            continue

        current_row_retries = 0
        processing_successful = False
        final_calculated_overoz = None

        while current_row_retries <= MAX_ROW_RETRIES and not processing_successful:
            if current_row_retries > 0:
                print(f"{COLORS['retry']}Retrying record {index+1} "
                      f"(Attempt {current_row_retries + 1}/{MAX_ROW_RETRIES + 1})...{COLORS['reset']}")
                time.sleep(ROW_RETRY_DELAY)

            messages = [{"role": "user", "content": final_prompt}]
            final_response_content = None
            interaction_failed = False
            flags_to_use = None

            interaction_attempts = 0
            while interaction_attempts < MAX_INTERACTION_ATTEMPTS:
                interaction_attempts += 1

                response = get_model_response(
                    client, MODEL_NAME, messages, env,
                    TEMPERATURE, TOP_P, MAX_TOKENS, REPETITION_PENALTY
                )

                if response is None or not response.choices:
                    print(f"{COLORS['warning']}Warning: Model interaction failed on attempt {current_row_retries + 1}.{COLORS['reset']}")
                    interaction_failed = True
                    break

                response_message = response.choices[0].message

                had_tool_calls = process_tool_calls(response_message, messages, env, use_colors)

                if not had_tool_calls:
                    final_response_content = response_message.content
                    break

            if interaction_failed:
                print(f"{COLORS['warning']}Warning: Using {FALLBACK_FLAGS} due to interaction failure.{COLORS['reset']}")
                flags_to_use = list(FALLBACK_FLAGS)
                error_count += 1

            elif interaction_attempts == MAX_INTERACTION_ATTEMPTS and final_response_content is None:
                print(f"{COLORS['warning']}Warning: Using {FALLBACK_FLAGS} due to max interaction attempts.{COLORS['reset']}")
                flags_to_use = list(FALLBACK_FLAGS)
                error_count += 1

            elif final_response_content is not None:
                extracted_flags = extract_answer_passes(final_response_content)
                if extracted_flags is None:
                    print(f"{COLORS['warning']}Warning: Using {FALLBACK_FLAGS} due to extraction failure. "
                          f"Response:\n{final_response_content[:200]}...{COLORS['reset']}")
                    flags_to_use = list(FALLBACK_FLAGS)
                    error_count += 1
                else:
                    flags_to_use = extracted_flags
                    print(f"{COLORS['info']}Info: Extracted flags: {flags_to_use}{COLORS['reset']}")

            else:
                print(f"{COLORS['warning']}Warning: Interaction ended unexpectedly. Using {FALLBACK_FLAGS}.{COLORS['reset']}")
                flags_to_use = list(FALLBACK_FLAGS)
                error_count += 1

            try:
                if PROJECT_TIME_FINAL:
                    from agent_r1.vllm_infer.project_time_api import (
                        evaluate_project_time_vs_o3, write_result_json,
                    )
                    project_result = evaluate_project_time_vs_o3(
                        filename, flags_to_use,
                        warmups=args.project_time_warmups,
                        timed_runs=args.project_time_runs,
                        timeout=args.project_time_timeout,
                    )
                    overoz_value = project_result["improvement_vs_o3"]
                    if args.project_audit_dir:
                        audit_name = _sanitize_for_filename(filename) + ".json"
                        write_result_json(project_result, os.path.join(args.project_audit_dir, audit_name))
                else:
                    overoz_value = get_improvement_over_baseline(
                        ll_code, flags_to_use, METRIC_TYPE, LLVM_TOOLS_PATH
                    )
            except Exception as e:
                print(f"{COLORS['warning']}Warning: improvement calculation raised: {e}{COLORS['reset']}")
                overoz_value = None

            if overoz_value is not None:
                elapsed_sec = time.time() - record_start_time
                baseline_label = "-O3" if METRIC_TYPE == "time" else "-Oz"
                pct = overoz_value * 100.0

                print(f"{COLORS['success']}"
                      f"Success: Record {index+1}/{len(df)} | "
                      f"file={filename} | "
                      f"flags_count={len(flags_to_use)} | "
                      f"improvement_vs_{baseline_label}={pct:+.3f}% | "
                      f"elapsed={elapsed_sec:.1f}s"
                      f"{COLORS['reset']}")
                print(f"{COLORS['success']}Record {index+1} OverOz = {overoz_value:.6f}{COLORS['reset']}")

                final_calculated_overoz = overoz_value
                processing_successful = True
                break

            else:
                print(f"{COLORS['warning']}Warning: OverOz calculation failed for flags {flags_to_use} "
                      f"(Attempt {current_row_retries + 1}). Retrying.{COLORS['reset']}")
                current_row_retries += 1

        if processing_successful and final_calculated_overoz is not None:
            overoz_scores.append(final_calculated_overoz)
        else:
            elapsed_sec = time.time() - record_start_time
            print(f"{COLORS['error']}"
                  f"Failed : Record {index+1}/{len(df)} | "
                  f"file={filename} | "
                  f"after {MAX_ROW_RETRIES + 1} retries | "
                  f"elapsed={elapsed_sec:.1f}s | "
                  f"excluded from average"
                  f"{COLORS['reset']}")
            error_count += 1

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
    print("Batch Processing Summary")
    print("=" * 50)
    print(f"Total records attempted: {processed_count}")
    print(f"Records included in Average OverOz: {len(overoz_scores)}")
    print(f"Records finally failed (excluded from avg): {error_count}")
    print(f"Total wall time: {batch_elapsed:.1f}s ({batch_elapsed/60:.1f} min); "
          f"avg {batch_elapsed/max(processed_count, 1):.1f}s/record")

    if overoz_scores:
        average_overoz = sum(overoz_scores) / len(overoz_scores)
        baseline_label = "-O3" if METRIC_TYPE == "time" else "-Oz"
        print(f"{COLORS['success']}Average OverOz Score (for included records): {average_overoz:.6f}{COLORS['reset']}")
        print(f"{COLORS['success']}  → improvement vs {baseline_label}: {average_overoz*100:+.3f}%{COLORS['reset']}")
    else:
        print(f"{COLORS['warning']}Warning: No valid OverOz scores were calculated for any record.{COLORS['reset']}")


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
