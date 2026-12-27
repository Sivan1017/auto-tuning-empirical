import re
import os
import json
import ast
import datetime
from typing import List, Union, Optional, Dict, Any, Tuple

from agent_r1.tool.tools.comiler_autotuning.raw_tool.metric import get_improvement_over_baseline


def read_llvm_ir_file(file_path):
    try:
        with open(file_path, 'r') as file:
            return file.read()
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return None


def extract_answer(solution_str: str) -> str:
    answer_pattern = r'<answer>(.*?)</answer>'
    match = re.search(answer_pattern, solution_str, re.DOTALL)

    if match:
        return match.group(1).strip()
    return None


def extract_think_content(assistant_block: str) -> Optional[str]:
    think_pattern = r'<think>(.*?)</think>'
    match = re.search(think_pattern, assistant_block, re.DOTALL)

    if match:
        return match.group(1).strip()
    return None


def extract_passes_from_think(think_content: str) -> Optional[List[str]]:
    pass_list_pattern = r'\[((?:"--[a-zA-Z0-9-]+"|\'--[a-zA-Z0-9-]+\')(?:\s*,\s*(?:"--[a-zA-Z0-9-]+"|\'--[a-zA-Z0-9-]+\'))*)\]'
    match = re.search(pass_list_pattern, think_content)

    if match:
        passes_str = match.group(1)
        passes = []
        for p in re.findall(r'(?:"(--[a-zA-Z0-9-]+)"|\'(--[a-zA-Z0-9-]+)\')', passes_str):
            pass_item = p[0] if p[0] else p[1]
            passes.append(pass_item)
        return passes
    return None


def extract_tool_call_data(assistant_block: str) -> Optional[Dict[str, Any]]:
    tool_call_pattern = r'<tool_call>(.*?)</tool_call>'
    match = re.search(tool_call_pattern, assistant_block, re.DOTALL)

    if not match:
        return None

    tool_call_content = match.group(1).strip()

    try:
        tool_data = json.loads(tool_call_content)
        return tool_data
    except json.JSONDecodeError:
        name_pattern = r'name\s*[=:]\s*["\']?([^"\']+)["\']?'
        args_pattern = r'arguments\s*[=:]\s*({.*?})'

        name_match = re.search(name_pattern, tool_call_content)
        args_match = re.search(args_pattern, tool_call_content, re.DOTALL)

        if name_match:
            tool_data = {"name": name_match.group(1)}

            if args_match:
                try:
                    tool_data["arguments"] = json.loads(args_match.group(1))
                except json.JSONDecodeError:
                    passes_pattern = r'optimization_passes\s*[=:]\s*(\[.*?\])'
                    passes_match = re.search(passes_pattern, args_match.group(1), re.DOTALL)
                    if passes_match:
                        try:
                            tool_data["arguments"] = {
                                "optimization_passes": json.loads(passes_match.group(1))
                            }
                        except json.JSONDecodeError:
                            pass

            return tool_data

    return None


def extract_passes_from_tool_call(tool_data: Dict[str, Any]) -> List[str]:
    if not tool_data or tool_data.get('name') != 'gen_autophase':
        return []

    arguments = tool_data.get('arguments', {})
    if not arguments:
        return []

    passes = arguments.get('optimization_passes', [])
    if isinstance(passes, list):
        return passes

    return []


def parse_optimization_sequence(sequence_str: str) -> List[str]:
    if not sequence_str:
        return []

    passes = re.findall(r'--?[a-zA-Z0-9-]+', sequence_str)
    if passes:
        return passes

    return []


def extract_conversation_blocks(text: str) -> List[Dict[str, str]]:
    blocks = []
    pattern = re.compile(r"<\|im_start\|>\s*(\w+)\s*\n?(.*?)<\|im_end\|>", re.DOTALL)
    matches = pattern.finditer(text)

    for match in matches:
        role = match.group(1).strip().lower()
        content = match.group(2).strip()
        if role in ["assistant", "user", "system"]:
            blocks.append({"role": role, "content": content})

    return blocks


def _save_debug_log(log_lines: List[str], solution: str, func_name: str):
    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        safe_func_name = func_name.replace("/", "_").replace("\\", "_")
        filename = f"debug_log_{safe_func_name}_{timestamp}.txt"

        log_content = "\n".join(log_lines)
        full_content = (f"{log_content}\n\n--- Solution String Processed ---\n"
                        f"{solution}\n--- End Solution String ---")

        with open(filename, "w", encoding="utf-8") as f:
            f.write(full_content)
    except Exception as e:
        print(f"Error saving debug log: {e}")


def _extract_json(tag: str, text: str) -> Optional[Dict[str, Any]]:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    if not match:
        return None

    content = match.group(1).strip()
    try:
        if content.startswith("```json"):
            content = content[len("```json"):].strip()
        if content.endswith("```"):
            content = content[:-len("```")].strip()

        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _extract_answer_list(text: str) -> Optional[List[str]]:
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if not match:
        return None

    content = match.group(1).strip()
    try:
        if content.startswith("```"):
            lines = content.splitlines()
            if len(lines) > 1:
                content = "\n".join(
                    lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
                ).strip()
            else:
                content = content[3:-3].strip()

        parsed = ast.literal_eval(content)

        if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
            return parsed if parsed == ['-Oz'] or (parsed and parsed != ['-Oz']) else None
        return None
    except (ValueError, SyntaxError, TypeError):
        return None


def _extract_think_content(text: str) -> Optional[str]:
    match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    return match.group(1).strip() if match else None


def compute_score_format(text: str, metric_type: str = "size") -> float:
    if not text or not isinstance(text, str):
        return 0.0

    fallback_sequence = ['-Oz']
    fallback_phrase = f"[Final Decision - Fallback to {fallback_sequence[0]}]"

    score = 0.0
    is_perfect_so_far = True

    if text.strip().startswith("<error>"):
        is_perfect_so_far = False
        return 0.0

    if "<error>" in text:
        is_perfect_so_far = False
    else:
        score += 0.10

    has_correct_start = text.startswith("<|im_start|>assistant")
    has_correct_end = text.strip().endswith("<|im_end|>")

    if has_correct_start:
        score += 0.08
    else:
        is_perfect_so_far = False

    if has_correct_end:
        score += 0.08
    else:
        is_perfect_so_far = False

    turns_raw = re.split(r'(<\|im_start\|>)', text)
    turns = []
    if len(turns_raw) > 1:
        for i in range(1, len(turns_raw), 2):
            if i + 1 < len(turns_raw):
                turns.append(turns_raw[i] + turns_raw[i + 1])

    if not turns:
        is_perfect_so_far = False
        return min(score, 0.99) if score > 0 else 0.0

    score += 0.04

    start_count = len(turns)
    end_count = text.count("<|im_end|>")
    if start_count == end_count:
        score += 0.10
    else:
        is_perfect_so_far = False

    initial_optimization_flags: Optional[List[str]] = None
    instrcount_improvement: Optional[float] = None
    find_best_improvement: Optional[float] = None
    find_best_sequence: Optional[List[str]] = None
    expected_path: Optional[str] = None
    last_tool_called: Optional[str] = None
    found_answer_tag_in_final_assistant_turn = False
    final_answer_content_validated = False

    expected_turn_type = 'assistant'
    num_turns = len(turns)
    points_per_think_phrase = 0.02

    for i, turn_text in enumerate(turns):
        is_last_turn = (i == num_turns - 1)
        turn_text_stripped = turn_text.strip()
        current_turn_score = 0.0

        has_turn_end_tag = turn_text_stripped.endswith("<|im_end|>")
        if has_turn_end_tag:
            current_turn_score += 0.01
        else:
            is_perfect_so_far = False

        content_match = re.match(r"<\|im_start\|>(.*?)<\|im_end\|>?$", turn_text_stripped, re.DOTALL)
        if not content_match:
            is_perfect_so_far = False
            score += current_turn_score
            continue

        turn_content = content_match.group(1).strip()

        actual_turn_type = None
        turn_payload = ""
        if turn_content.startswith("assistant"):
            actual_turn_type = 'assistant'
        elif turn_content.startswith("user"):
            actual_turn_type = 'user'

        if actual_turn_type:
            turn_payload = turn_content[len(actual_turn_type):].strip()
            current_turn_score += 0.01

            if actual_turn_type != expected_turn_type:
                is_perfect_so_far = False
                expected_turn_type = actual_turn_type
            else:
                current_turn_score += 0.01
        else:
            is_perfect_so_far = False
            expected_turn_type = 'user' if expected_turn_type == 'assistant' else 'assistant'
            score += current_turn_score
            continue

        think_content = _extract_think_content(turn_payload)
        tool_call_json = _extract_json("tool_call", turn_payload)
        tool_response_json = _extract_json("tool_response", turn_payload)
        answer_list = None

        has_think_tag = think_content is not None
        if actual_turn_type == 'assistant':
            if has_think_tag:
                current_turn_score += 0.01
            else:
                is_perfect_so_far = False

        phrase_found = False
        required_phrase = None

        if i == 0 and actual_turn_type == 'assistant':
            required_phrase = "[Initial Pass Sequence Analysis]"
            if has_think_tag and required_phrase in think_content:
                phrase_found = True
                current_turn_score += points_per_think_phrase
            if not phrase_found and has_think_tag:
                is_perfect_so_far = False

            tool_call_ok = False
            if tool_call_json:
                current_turn_score += 0.03
                last_tool_called = tool_call_json.get("name")
                if last_tool_called == "instrcount":
                    current_turn_score += 0.04
                    args = tool_call_json.get("arguments", {})
                    if isinstance(args, dict):
                        current_turn_score += 0.01
                        initial_optimization_flags = args.get("optimization_flags")
                        filename_ok = isinstance(args.get("filename"), str) and args["filename"]
                        flags_ok = isinstance(initial_optimization_flags, list)
                        if filename_ok:
                            current_turn_score += 0.02
                        else:
                            is_perfect_so_far = False
                        if flags_ok:
                            current_turn_score += 0.02
                        else:
                            is_perfect_so_far = False
                        tool_call_ok = filename_ok and flags_ok
                    else:
                        is_perfect_so_far = False
                else:
                    is_perfect_so_far = False
            else:
                is_perfect_so_far = False

            expected_turn_type = 'user'

        elif i == 1 and actual_turn_type == 'user':
            response_ok = False
            if tool_response_json:
                current_turn_score += 0.04
                status = tool_response_json.get("status")

                if status == "success":
                    current_turn_score += 0.02
                    imp = tool_response_json.get("improvement_over_baseline")

                    if isinstance(imp, (int, float)):
                        current_turn_score += 0.04
                        instrcount_improvement = float(imp)
                        expected_path = 'A' if instrcount_improvement > 0 else 'B'
                        response_ok = True
                    else:
                        is_perfect_so_far = False

                elif status == "error":
                    current_turn_score += 0.02
                    instrcount_improvement = -1.0
                    expected_path = 'B'
                    response_ok = True
                else:
                    is_perfect_so_far = False
            else:
                is_perfect_so_far = False

            expected_turn_type = 'assistant'

        elif i == 2 and actual_turn_type == 'assistant':
            if expected_path is None:
                is_perfect_so_far = False

            elif expected_path == 'A':
                required_phrase = "[Result Analysis]"
                if has_think_tag and required_phrase in think_content:
                    phrase_found = True
                    current_turn_score += points_per_think_phrase
                if not phrase_found and has_think_tag:
                    is_perfect_so_far = False

                if tool_call_json:
                    is_perfect_so_far = False
                else:
                    current_turn_score += 0.02

                if not is_last_turn:
                    is_perfect_so_far = False
                else:
                    current_turn_score += 0.03
                    answer_list = _extract_answer_list(turn_payload)
                    if answer_list is not None:
                        current_turn_score += 0.05
                        found_answer_tag_in_final_assistant_turn = True
                        if initial_optimization_flags is not None and answer_list == initial_optimization_flags:
                            current_turn_score += 0.08
                            final_answer_content_validated = True
                        else:
                            is_perfect_so_far = False
                    else:
                        is_perfect_so_far = False

            elif expected_path == 'B':
                required_phrase = "[Finding Better Pass Sequence]"
                if has_think_tag and required_phrase in think_content:
                    phrase_found = True
                    current_turn_score += points_per_think_phrase
                if not phrase_found and has_think_tag:
                    is_perfect_so_far = False

                if _extract_answer_list(turn_payload) is not None:
                    is_perfect_so_far = False
                else:
                    current_turn_score += 0.02

                tool_call_ok = False
                if tool_call_json:
                    current_turn_score += 0.03
                    last_tool_called = tool_call_json.get("name")
                    if last_tool_called == "find_best_pass_sequence":
                        current_turn_score += 0.04
                        args = tool_call_json.get("arguments", {})
                        if isinstance(args, dict):
                            current_turn_score += 0.01
                            if isinstance(args.get("filename"), str) and args["filename"]:
                                current_turn_score += 0.02
                                tool_call_ok = True
                            else:
                                is_perfect_so_far = False
                        else:
                            is_perfect_so_far = False
                    else:
                        is_perfect_so_far = False
                else:
                    is_perfect_so_far = False

                expected_turn_type = 'user'

        elif i == 3 and actual_turn_type == 'user':
            if expected_path == 'B':
                response_ok = False
                if tool_response_json:
                    current_turn_score += 0.04
                    status = tool_response_json.get("status")

                    if status == "success":
                        current_turn_score += 0.02
                        imp = tool_response_json.get("improvement_percentage")
                        seq = tool_response_json.get("best_pass_sequence")
                        imp_ok = isinstance(imp, (int, float))
                        seq_ok = isinstance(seq, list) and all(isinstance(p, str) for p in seq)

                        if imp_ok:
                            current_turn_score += 0.03
                        else:
                            is_perfect_so_far = False

                        if seq_ok:
                            current_turn_score += 0.03
                        else:
                            is_perfect_so_far = False

                        if imp_ok and seq_ok:
                            find_best_improvement = float(imp)
                            find_best_sequence = seq
                            response_ok = True

                    elif status == "error":
                        current_turn_score += 0.02
                        find_best_improvement = -1.0
                        find_best_sequence = None
                        response_ok = True
                    else:
                        is_perfect_so_far = False
                else:
                    is_perfect_so_far = False

                expected_turn_type = 'assistant'
            else:
                is_perfect_so_far = False

        elif i == 4 and actual_turn_type == 'assistant':
            if expected_path == 'B':
                required_phrase = None
                if find_best_improvement is not None:
                    required_phrase = (
                        "[Final Decision - Found Improved Sequence]"
                        if find_best_improvement > 0
                        else fallback_phrase
                    )
                    if has_think_tag and required_phrase in think_content:
                        phrase_found = True
                        current_turn_score += points_per_think_phrase
                    if not phrase_found and has_think_tag:
                        is_perfect_so_far = False
                elif has_think_tag:
                    is_perfect_so_far = False

                if tool_call_json:
                    is_perfect_so_far = False
                else:
                    current_turn_score += 0.02

                if not is_last_turn:
                    is_perfect_so_far = False
                else:
                    current_turn_score += 0.03
                    answer_list = _extract_answer_list(turn_payload)
                    if answer_list is not None:
                        current_turn_score += 0.05
                        found_answer_tag_in_final_assistant_turn = True

                        answer_value_ok = False
                        if find_best_improvement is not None and find_best_sequence is not None and find_best_improvement > 0:
                            if answer_list == find_best_sequence:
                                answer_value_ok = True
                        elif find_best_improvement is not None:
                            if answer_list == fallback_sequence:
                                answer_value_ok = True

                        if answer_value_ok:
                            current_turn_score += 0.08
                            final_answer_content_validated = True
                        else:
                            is_perfect_so_far = False
                    else:
                        is_perfect_so_far = False

            else:
                is_perfect_so_far = False

        elif i > 4:
            is_perfect_so_far = False

        score += current_turn_score
        expected_turn_type = 'user' if actual_turn_type == 'assistant' else 'assistant'

    if expected_path == 'A':
        if num_turns != 3:
            is_perfect_so_far = False
    elif expected_path == 'B':
        if num_turns != 5:
            is_perfect_so_far = False
    elif expected_path is None and num_turns > 0:
        is_perfect_so_far = False

    final_additive_score = score

    if is_perfect_so_far:
        final_additive_score = 1.5
        print(f"Additive Score Accumulated: {final_additive_score:.2f}")
        return final_additive_score
    else:
        print(f"Additive Score Accumulated: {final_additive_score:.2f}")
        return min(final_additive_score, 1.49)


def trace_agent_optimization_process(
    solution_str: str,
    ll_code: str,
    metric_type: str = "size",
) -> Tuple[List[str], float]:
    if solution_str is None or ll_code is None:
        return [], 0.0

    try:
        assistant_blocks = re.findall(
            r'<\|im_start\|>assistant\n(.*?)<\|im_end\|>',
            solution_str, re.DOTALL
        )
        if not assistant_blocks:
            return [], 0.0

        last_block = assistant_blocks[-1]
        answer_content = extract_answer(last_block)

        if not answer_content:
            return [], 0.0

        final_pass_list = parse_optimization_sequence(answer_content)

        if not final_pass_list:
            return [], 0.0

        llvm_tools_path = os.path.join(
            os.path.dirname(__file__),
            '../../../agent_r1/tool/tools/comiler_autotuning/raw_tool/'
        )

        try:
            improvement = get_improvement_over_baseline(
                ll_code, final_pass_list, metric_type, llvm_tools_path
            )
            return final_pass_list, float(improvement)
        except Exception as e:
            print(f"[DEBUG] Error calculating improvement: {e}")
            return final_pass_list, 0.0

    except Exception as e:
        print(f"[DEBUG] Error in trace_agent_optimization_process: {e}")
        return [], 0.0


def compute_score_answer(
    solution_str: Optional[str],
    ground_truth: Optional[Union[str, List[str]]],
    metric_type: str = "size",
) -> float:
    if solution_str is None or ground_truth is None:
        return 0.0

    try:
        filename = ground_truth if isinstance(ground_truth, str) else ground_truth[0]

        default_ll_dir = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", "..", "..",
            "examples", "data_preprocess", "llvmir_datasets",
        ))
        ll_dir = os.environ.get("LLVM_IR_DIR", default_ll_dir)
        ll_file_path = os.path.join(ll_dir, filename)
        ll_code = read_llvm_ir_file(ll_file_path)

        if not ll_code:
            return 0.0

        pass_list, improvement = trace_agent_optimization_process(solution_str, ll_code, metric_type)
        print(f"[DEBUG] metric_type={metric_type}, pass_list={pass_list}, improvement={improvement}")

        if not pass_list:
            return 0.0

        reward = improvement * 30
        return reward

    except Exception as e:
        print(f"[DEBUG] Error in compute_score_answer: {e}")
        return 0.0


def compute_score_format_answer(
    solution_str: str,
    ground_truth: Union[str, List[str]],
    metric_type: str = "size",
) -> float:
    if solution_str is None or ground_truth is None:
        return 0.0

    try:
        format_reward = compute_score_format(solution_str)
        answer_reward = compute_score_answer(solution_str, ground_truth, metric_type)

        total_reward = 0.5 * format_reward + 0.5 * answer_reward
        return total_reward

    except Exception as e:
        print(f"[DEBUG] Error in compute_score_format_answer: {e}")
        return 0.0
