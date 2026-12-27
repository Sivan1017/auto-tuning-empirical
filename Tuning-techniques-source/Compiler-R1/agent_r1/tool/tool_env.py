import re
import json
import os
import random
import time
import traceback
from typing import Dict, List, Any, Tuple, Optional
from abc import ABC, abstractmethod
from collections import defaultdict
from copy import deepcopy

from agent_r1.tool.tool_base import Tool


def _append_tool_timing(record: Dict[str, Any]) -> None:
    log_path = os.environ.get("TOOL_TIMING_LOG")
    if not log_path:
        return
    try:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


def step(env: 'ToolEnv', action_text: str):
    env.steps_taken += 1

    action = env.extract_tool_call(action_text)

    if action == env.INVALID_ACTION:
        result = ("Invalid tool call format. "
                  "Please use <tool_call>{\"name\": \"tool_name\", "
                  "\"arguments\": {params_json}}</tool_call> format.")
        reward = env.PENALTY_FOR_INVALID
        env._update_tracking_variables(
            response=action_text, action=action,
            action_is_valid=False, action_is_effective=False, reward=reward
        )
        return result, reward, False, {"action_is_valid": False, "action_is_effective": False}

    tool_name = action["tool"]
    tool_args = action["args"]

    if tool_name not in env.tool_map:
        result = f"Unknown tool: {tool_name}"
        reward = env.PENALTY_FOR_INEFFECTIVE
        env._update_tracking_variables(
            response=action_text, action=action,
            action_is_valid=True, action_is_effective=False, reward=reward
        )
        return result, reward, False, {"action_is_valid": True, "action_is_effective": False}

    tool = env.tool_map[tool_name]

    is_valid, error_msg = tool.validate_args(tool_args)
    if not is_valid:
        result = f"Invalid arguments for tool '{tool_name}': {error_msg}"
        reward = env.PENALTY_FOR_INEFFECTIVE
        env._update_tracking_variables(
            response=action_text, action=action,
            action_is_valid=True, action_is_effective=False, reward=reward
        )
        return result, reward, False, {"action_is_valid": True, "action_is_effective": False}

    try:
        start_time = time.perf_counter()
        result = tool.execute(tool_args)
        elapsed = time.perf_counter() - start_time
        reward = tool.calculate_reward(tool_args, result)

        env.tool_history.append({
            "tool": tool_name,
            "args": tool_args,
            "result": result,
            "elapsed_s": elapsed,
        })
        _append_tool_timing({
            "event": "tool_call",
            "mode": "single",
            "tool": tool_name,
            "env_id": id(env),
            "step_in_env": env.steps_taken,
            "elapsed_s": elapsed,
            "reward": reward,
            "args": tool_args,
            "result": result,
        })

        done = env.steps_taken >= env.max_turns

        env._update_tracking_variables(
            response=action_text, action=action,
            action_is_valid=True, action_is_effective=True, reward=reward
        )
        return result, reward, done, {"action_is_valid": True, "action_is_effective": True}

    except Exception as e:
        error_trace = traceback.format_exc()
        result = f"Error executing tool '{tool_name}': {str(e)}"
        reward = env.PENALTY_FOR_INEFFECTIVE

        env._update_tracking_variables(
            response=action_text, action=action,
            action_is_valid=True, action_is_effective=False, reward=reward
        )
        return result, reward, False, {"action_is_valid": True, "action_is_effective": False}


def step_batch(envs: List['ToolEnv'], action_texts: List[str]):
    assert len(envs) == len(action_texts), "Number of environments and actions must match"

    tool_groups = {}
    tool_indices = {}
    env_indices = {}
    action_map = {}
    results = [None] * len(envs)

    for i, (env, action_text) in enumerate(zip(envs, action_texts)):
        action = env.extract_tool_call(action_text)
        action_map[i] = (env, action, action_text)

        if action == env.INVALID_ACTION:
            result = ("Invalid tool call format. "
                      "Please use <tool_call>{\"name\": \"tool_name\", "
                      "\"arguments\": {params_json}}</tool_call> format.")
            env.steps_taken += 1
            env._update_tracking_variables(
                response=action_text, action=action,
                action_is_valid=False, action_is_effective=False,
                reward=env.PENALTY_FOR_INVALID
            )
            results[i] = (result, env.PENALTY_FOR_INVALID, False,
                          {"action_is_valid": False, "action_is_effective": False})
            continue

        tool_name = action["tool"]
        tool_args = action["args"]

        if tool_name not in env.tool_map:
            result = f"Unknown tool: {tool_name}"
            env.steps_taken += 1
            env._update_tracking_variables(
                response=action_text, action=action,
                action_is_valid=True, action_is_effective=False,
                reward=env.PENALTY_FOR_INEFFECTIVE
            )
            results[i] = (result, env.PENALTY_FOR_INEFFECTIVE, False,
                          {"action_is_valid": True, "action_is_effective": False})
            print(f"[WARNING] Unknown tool: {result}")
            continue

        tool = env.tool_map[tool_name]

        is_valid, error_msg = tool.validate_args(tool_args)
        if not is_valid:
            result = f"Invalid arguments for tool '{tool_name}': {error_msg}"
            env.steps_taken += 1
            env._update_tracking_variables(
                response=action_text, action=action,
                action_is_valid=True, action_is_effective=False,
                reward=env.PENALTY_FOR_INEFFECTIVE
            )
            results[i] = (result, env.PENALTY_FOR_INEFFECTIVE, False,
                          {"action_is_valid": True, "action_is_effective": False})
            print(f"[WARNING] Invalid arguments for tool: {result}")
            continue

        if tool_name not in tool_groups:
            tool_groups[tool_name] = []
            tool_indices[tool_name] = []
            env_indices[tool_name] = []

        tool_groups[tool_name].append(tool_args)
        tool_indices[tool_name].append(i)
        env_indices[tool_name].append(env)

    for tool_name, args_list in tool_groups.items():
        indices = tool_indices[tool_name]
        envs_list = env_indices[tool_name]

        tool = envs_list[0].tool_map[tool_name]

        batch_start = time.perf_counter()
        item_starts = [0.0] * len(args_list)
        item_ends = [0.0] * len(args_list)
        batch_results = []
        for item_pos, args in enumerate(args_list):
            item_starts[item_pos] = time.perf_counter()
            batch_results.append(tool.execute(args))
            item_ends[item_pos] = time.perf_counter()
        batch_elapsed = time.perf_counter() - batch_start

        for item_pos, (idx, env, result, args) in enumerate(zip(indices, envs_list, batch_results, args_list)):
            env.steps_taken += 1
            reward = tool.calculate_reward(args, result)

            elapsed = item_ends[item_pos] - item_starts[item_pos]
            env.tool_history.append({"tool": tool_name, "args": args, "result": result, "elapsed_s": elapsed})

            done = env.steps_taken >= env.max_turns

            action_text = action_texts[idx]
            action = action_map[idx][1]
            env._update_tracking_variables(
                response=action_text, action=action,
                action_is_valid=True, action_is_effective=True, reward=reward
            )

            results[idx] = (result, reward, done, {"action_is_valid": True, "action_is_effective": True})

            _append_tool_timing({
                "event": "tool_call",
                "mode": "batch",
                "tool": tool_name,
                "batch_size_for_tool": len(args_list),
                "batch_elapsed_s": batch_elapsed,
                "batch_item_pos": item_pos,
                "active_index": idx,
                "env_id": id(env),
                "step_in_env": env.steps_taken,
                "elapsed_s": elapsed,
                "reward": reward,
                "done": done,
                "args": args,
                "result": result,
            })

    return results


class ToolEnv:

    INVALID_ACTION = {"tool": "invalid", "args": {}}
    PENALTY_FOR_INVALID = -0.1
    PENALTY_FOR_INEFFECTIVE = -0.05

    def __init__(self, tools: List[Tool] = None, max_turns: int = 10):
        self.tools = tools or []
        self.tool_map = {tool.name: tool for tool in self.tools}
        self.tool_desc = [tool.get_description() for tool in self.tools]
        self.max_turns = max_turns
        self.reset_tracking_variables()

    def tools_format_func(self) -> str:
        template = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>"""
        tools = "\n".join([
            f"{json.dumps(tool.get_description(), ensure_ascii=False)}"
            for tool in self.tools
        ])
        return template.format(tools=tools)

    def reset_tracking_variables(self):
        self.rewards = []
        self.tool_history = []
        self.steps_taken = 0
        self._actions = []
        self._actions_valid = []
        self._actions_effective = []

    def get_tracking_variables(self) -> Dict:
        return {
            "rewards": self.rewards,
            "total_reward": sum(self.rewards),
            "steps_taken": self.steps_taken,
            "tool_history": self.tool_history,
            "actions": self._actions,
            "actions_valid": self._actions_valid,
            "actions_effective": self._actions_effective,
        }

    def _update_tracking_variables(
            self,
            response: str,
            action: Any,
            action_is_valid: bool,
            action_is_effective: bool,
            reward: float,
    ):
        self._actions.append(response)

        if action_is_valid:
            self._actions_valid.append(action)
        else:
            self._actions_valid.append(None)

        if action_is_effective:
            self._actions_effective.append(action)
        else:
            self._actions_effective.append(None)

        self.rewards.append(reward)

    def extract_tool_call(self, text: str) -> Dict:
        tool_call_pattern = r'<tool_call>(.*?)</tool_call>'
        tool_call_match = re.search(tool_call_pattern, text, re.DOTALL)

        if not tool_call_match:
            return self.INVALID_ACTION

        try:
            tool_call_json = tool_call_match.group(1).strip()

            tool_call_data = json.loads(tool_call_json)

            if "name" not in tool_call_data:
                return self.INVALID_ACTION

            tool_name = tool_call_data["name"]
            tool_args = tool_call_data.get("arguments", {})

            if not isinstance(tool_name, str) or not isinstance(tool_args, dict):
                return self.INVALID_ACTION

            return {"tool": tool_name, "args": tool_args}

        except json.JSONDecodeError:
            return self.INVALID_ACTION
        except Exception:
            return self.INVALID_ACTION

    def get_tool_history_context(self) -> str:
        if not self.tool_history:
            return "No tool call history yet."

        context = "Tool call history:\n"
        for i, call in enumerate(self.tool_history):
            context += f"{i+1}. Tool: {call['tool']}\n"
            context += f"   Arguments: {json.dumps(call['args'], ensure_ascii=False)}\n"
            context += f"   Result: {call['result']}\n\n"

        return context

    def get_available_tools_description(self) -> str:
        if not self.tools:
            return "No tools available."

        descriptions = ["Available tools:"]
        for tool in self.tools:
            descriptions.append(tool.get_simple_description())

        return "\n\n".join(descriptions)

    def copy(self):
        env = ToolEnv(tools=self.tools, max_turns=self.max_turns)
        env.tool_history = deepcopy(self.tool_history)
        env.rewards = deepcopy(self.rewards)
        env.steps_taken = self.steps_taken
        env._actions = deepcopy(self._actions)
        env._actions_valid = deepcopy(self._actions_valid)
        env._actions_effective = deepcopy(self._actions_effective)
        return env
