import torch
import re
import json
import os
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass

import random

from .tensor_helper import TensorHelper, TensorConfig
from agent_r1.tool.tool_env import ToolEnv, step, step_batch
from verl import DataProto
from verl.utils.tracking import Tracking


@dataclass
class ToolGenerationConfig:
    max_turns: int
    max_start_length: int
    max_prompt_length: int
    max_response_length: int
    max_tool_response_length: int
    num_gpus: int
    use_batch_tool_calls: bool = False
    tool_call_start: str = "<tool_call>"
    tool_call_end: str = "</tool_call>"
    tool_response_start: str = "<tool_response>"
    tool_response_end: str = "</tool_response>"
    tool_custom_response_template: str = ""


class ToolGenerationManager:

    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config: ToolGenerationConfig,
        is_validation: bool = False,
    ):
        self.tokenizer = tokenizer
        self.actor_rollout_wg = actor_rollout_wg
        self.config = config
        self.is_validation = is_validation

        self.tensor_fn = TensorHelper(TensorConfig(
            pad_token_id=tokenizer.pad_token_id,
            max_prompt_length=config.max_prompt_length,
            max_tool_response_length=config.max_tool_response_length,
            max_start_length=config.max_start_length,
        ))

    def _batch_tokenize(self, responses: List[str]) -> torch.Tensor:
        return self.tokenizer(
            responses,
            add_special_tokens=False,
            return_tensors='pt',
            padding="longest"
        )['input_ids']

    def _process_tool_call(self, responses_str) -> Tuple[List[str], List[bool]]:
        def process_single_response(resp):
            tool_pattern = r'<tool_call>(.*?)</tool_call>'
            match = re.search(tool_pattern, resp, re.DOTALL)

            if not match:
                return resp + self.tokenizer.eos_token, False

            resp = resp.split(self.config.tool_call_end)[0] + self.config.tool_call_end

            return resp + self.tokenizer.eos_token, True

        return (
            [process_single_response(resp)[0] for resp in responses_str],
            [process_single_response(resp)[1] for resp in responses_str]
        )

    def _postprocess_responses(self, responses: torch.Tensor) -> torch.Tensor:
        responses_str = self.tokenizer.batch_decode(
            responses,
            skip_special_tokens=True
        )

        responses_str, active_masks = self._process_tool_call(responses_str)

        cleaned_token_ids = self._batch_tokenize(responses_str)

        return cleaned_token_ids, responses_str, torch.tensor(active_masks, dtype=torch.bool)

    def _process_tool_responses(self, tool_responses: List[str]) -> torch.Tensor:
        tool_responses_ids = self.tokenizer(
            tool_responses,
            padding='longest',
            return_tensors='pt'
        )['input_ids']

        if tool_responses_ids.shape[1] > self.config.max_tool_response_length:
            print("[WARNING] TOOL RESPONSE TOO LONG, CONSIDER CHANGING YOUR CONFIG")
            tool_responses_ids = tool_responses_ids[:, :self.config.max_tool_response_length]

        return tool_responses_ids

    def _execute_tool_calls(self, response_strs: List[str],
                            envs: List[ToolEnv],
                            active_mask: torch.Tensor) -> List[str]:
        active_list = active_mask.tolist() if isinstance(active_mask, torch.Tensor) else active_mask

        tool_responses = [""] * len(response_strs)

        for i, (resp, env, active) in enumerate(zip(response_strs, envs, active_list)):
            if not active:
                continue

            result = step(env, resp)
            tool_response = result[0]

            tool_responses[i] = self.config.tool_custom_response_template.format(
                tool_response=tool_response
            )

        return tool_responses

    def _execute_tool_calls_batch(self, response_strs: List[str],
                                  envs: List[ToolEnv],
                                  active_mask: torch.Tensor) -> List[str]:
        active_list = active_mask.tolist() if isinstance(active_mask, torch.Tensor) else active_mask

        active_envs = []
        active_responses = []
        active_indices = []

        for i, (env, resp, active) in enumerate(zip(envs, response_strs, active_list)):
            if active:
                active_envs.append(env)
                active_responses.append(resp)
                active_indices.append(i)

        tool_responses = [""] * len(response_strs)

        if not active_envs:
            return tool_responses

        batch_results = step_batch(active_envs, active_responses)

        for idx, result in zip(active_indices, batch_results):
            if result is None:
                tool_responses[idx] = ""
            else:
                tool_response = result[0]
                tool_responses[idx] = self.config.tool_custom_response_template.format(
                    tool_response=tool_response
                )

        return tool_responses

    def _update_rolling_state(self, rollings, cur_responses: torch.Tensor,
                              tool_responses_ids: torch.Tensor) -> Dict:
        new_input_ids = self.tensor_fn.concatenate_with_padding([
            rollings.batch['input_ids'],
            cur_responses,
            tool_responses_ids
        ])

        new_attention_mask = self.tensor_fn.create_attention_mask(new_input_ids)
        new_position_ids = self.tensor_fn.create_position_ids(new_attention_mask)

        effective_len = new_attention_mask.sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        return DataProto.from_dict({
            'input_ids': new_input_ids[:, -max_len:],
            'position_ids': new_position_ids[:, -max_len:],
            'attention_mask': new_attention_mask[:, -max_len:]
        })

    def _update_right_side(self, right_side: Dict,
                           cur_responses: torch.Tensor,
                           tool_responses_ids: torch.Tensor) -> Dict:
        responses = self.tensor_fn.concatenate_with_padding([
            right_side['responses'],
            cur_responses,
            tool_responses_ids
        ], pad_to_left=False)

        effective_len = self.tensor_fn.create_attention_mask(responses).sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        return {'responses': responses[:, :max_len]}

    def _generate_with_gpu_padding(self, active_batch: DataProto) -> DataProto:
        num_gpus = self.config.num_gpus

        if num_gpus <= 1:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        batch_size = active_batch.batch['input_ids'].shape[0]
        remainder = batch_size % num_gpus

        if remainder == 0:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        padding_size = num_gpus - remainder
        padded_batch = {}

        for k, v in active_batch.batch.items():
            pad_sequence = v[0:1].repeat(padding_size, *[1] * (len(v.shape) - 1))
            padded_batch[k] = torch.cat([v, pad_sequence], dim=0)

        padded_active_batch = DataProto.from_dict(padded_batch)

        padded_output = self.actor_rollout_wg.generate_sequences(padded_active_batch)

        trimmed_batch = {k: v[:-padding_size] for k, v in padded_output.batch.items()}

        if hasattr(padded_output, 'meta_info') and padded_output.meta_info:
            trimmed_meta = {}
            for k, v in padded_output.meta_info.items():
                if isinstance(v, torch.Tensor):
                    trimmed_meta[k] = v[:-padding_size]
                else:
                    trimmed_meta[k] = v
            padded_output.meta_info = trimmed_meta

        padded_output.batch = trimmed_batch
        return padded_output

    def run_llm_loop(self, gen_batch, envs: List[Any] = None,
                     initial_input_ids: torch.Tensor = None) -> Tuple[Dict, Dict]:
        original_left_side = {
            'input_ids': initial_input_ids[:, -self.config.max_start_length:]
        }
        original_right_side = {'responses': initial_input_ids[:, []]}

        batch_size = gen_batch.batch['input_ids'].shape[0]

        active_mask = torch.ones(batch_size, dtype=torch.bool)
        turns = torch.zeros(batch_size, dtype=torch.int32)
        active_num_list = [active_mask.sum().item()]

        rollings = gen_batch

        for step_idx in range(self.config.max_turns):
            if not active_mask.sum():
                break

            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=['input_ids', 'attention_mask', 'position_ids']
            )

            rollings_active = DataProto.from_dict({
                k: v[active_mask] for k, v in rollings.batch.items()
            })

            gen_output = self._generate_with_gpu_padding(rollings_active)

            meta_info = gen_output.meta_info

            responses_ids, responses_str, new_active_masks = self._postprocess_responses(
                gen_output.batch['responses']
            )

            responses_ids, responses_str = self.tensor_fn._example_level_pad(
                responses_ids, responses_str, active_mask
            )

            active_mask[active_mask.clone()] = new_active_masks

            turns[active_mask] += 1

            if self.config.use_batch_tool_calls:
                tool_responses = self._execute_tool_calls_batch(responses_str, envs, active_mask)
            else:
                tool_responses = self._execute_tool_calls(responses_str, envs, active_mask)

            active_num_list.append(active_mask.sum().item())

            tool_responses_ids = self._process_tool_responses(tool_responses)

            rollings = self._update_rolling_state(
                rollings,
                responses_ids,
                tool_responses_ids
            )

            original_right_side = self._update_right_side(
                original_right_side,
                responses_ids,
                tool_responses_ids
            )

        print("ACTIVE_TRAJ_NUM:", active_num_list)

        original_right_side['turns'] = turns

        return self._compose_final_output(original_left_side, original_right_side, meta_info)

    def _compose_final_output(self, left_side: Dict,
                              right_side: Dict,
                              meta_info: Dict) -> Tuple[Dict, Dict]:
        final_output = right_side.copy()
        final_output['prompts'] = left_side['input_ids']

        final_output['input_ids'] = torch.cat([
            left_side['input_ids'],
            right_side['responses']
        ], dim=1)

        final_output['attention_mask'] = torch.cat([
            self.tensor_fn.create_attention_mask(left_side['input_ids']),
            self.tensor_fn.create_attention_mask(final_output['responses'])
        ], dim=1)

        final_output['position_ids'] = self.tensor_fn.create_position_ids(
            final_output['attention_mask']
        )

        final_output = DataProto.from_dict(final_output)

        final_output.meta_info.update(meta_info)

        return final_output
