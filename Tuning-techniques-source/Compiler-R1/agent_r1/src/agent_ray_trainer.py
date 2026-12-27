import os
import json
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Type, Dict, Tuple
from copy import deepcopy
import re

import ray
import numpy as np
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayResourcePool, RayWorkerGroup, RayClassWithInitArgs
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from .metric_utils import compute_data_metrics, compute_throughout_metrics, compute_timing_metrics, reduce_metrics
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from .agent_rl_dataset import ToolRLDataset, collate_fn
from verl.utils.tracking import ValidationGenerationsLogger
from torch.utils.data import RandomSampler, SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from agent_r1.llm_agent.generation import ToolGenerationManager, ToolGenerationConfig
from agent_r1.tool.tool_env import ToolEnv

WorkerType = Type[Worker]


class Role(Enum):
    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    GAE = 'gae'
    GRPO = 'grpo'
    REINFORCE_PLUS_PLUS = 'reinforce_plus_plus'
    REMAX = 'remax'
    RLOO = 'rloo'


@dataclass
class ResourcePoolManager:
    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes,
                use_gpu=True,
                max_colocate_count=1,
                name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        return sum([
            n_gpus
            for process_on_nodes in self.resource_pool_spec.values()
            for n_gpus in process_on_nodes
        ])

    def _check_resource_available(self):
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {
            node: node_info.get('GPU', 0)
            for node, node_info in node_available_resources.items()
        }

        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum([
            n_gpus
            for process_on_nodes in self.resource_pool_spec.values()
            for n_gpus in process_on_nodes
        ])
        if total_available_gpus < total_required_gpus:
            raise ValueError(
                f"Total available GPUs {total_available_gpus} is less than "
                f"total desired GPUs {total_required_gpus}"
            )

        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(
                    f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes} "
                    f"cannot be satisfied in this ray cluster"
                )


import torch
from verl.utils.torch_functional import masked_mean


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty='kl'):
    responses = data.batch['responses']
    response_length = responses.size(1)
    token_level_scores = data.batch['token_level_scores']
    batch_size = data.batch.batch_size[0]
    attention_mask = data.batch['attention_mask']

    response_mask = attention_mask[:, -response_length:]

    if 'ref_log_prob' in data.batch.keys():
        kld = core_algos.kl_penalty(
            data.batch['old_log_probs'],
            data.batch['ref_log_prob'],
            kl_penalty=kl_penalty
        )
        kld = kld * response_mask
        beta = kl_ctrl.value
    else:
        beta = 0
        kld = torch.zeros_like(response_mask, dtype=torch.float32)

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)
    current_kl = torch.mean(current_kl, dim=0).item()

    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)

    data.batch['token_level_rewards'] = token_level_rewards
    metrics = {'critic/kl': current_kl, 'critic/kl_coeff': beta}
    return data, metrics


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1):
    if adv_estimator == AdvantageEstimator.GAE:
        values = data.batch['values']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]
        token_level_rewards = data.batch['token_level_rewards']

        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=token_level_rewards,
            values=values,
            eos_mask=response_mask,
            gamma=gamma,
            lam=lam
        )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns

    elif adv_estimator == AdvantageEstimator.GRPO:
        token_level_rewards = data.batch['token_level_rewards']
        index = data.non_tensor_batch['uid']

        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]

        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards,
            eos_mask=response_mask,
            index=index
        )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns

    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        token_level_rewards = data.batch['token_level_rewards']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]

        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=token_level_rewards,
            eos_mask=response_mask,
            gamma=gamma
        )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns

    elif adv_estimator == AdvantageEstimator.REMAX:
        token_level_rewards = data.batch['token_level_rewards']
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]
        reward_baselines = data.batch['reward_baselines']

        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=token_level_rewards,
            reward_baselines=reward_baselines,
            eos_mask=response_mask
        )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns

    elif adv_estimator == AdvantageEstimator.RLOO:
        token_level_rewards = data.batch['token_level_rewards']
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]

        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=token_level_rewards,
            eos_mask=response_mask,
            index=index
        )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns

    else:
        raise NotImplementedError

    return data


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    timing_raw[name] = timer.last


def _append_probe_summary(record: Dict) -> None:
    log_path = os.environ.get("ROLLOUT_SUMMARY_LOG")
    if not log_path:
        return
    try:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


class RayAgentTrainer(object):

    def __init__(self,
                 config,
                 tokenizer,
                 role_worker_mapping: dict[Role, WorkerType],
                 resource_pool_manager: ResourcePoolManager,
                 ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
                 processor=None,
                 reward_fn=None,
                 val_reward_fn=None,
                 env: ToolEnv = None,
                 val_env: ToolEnv = None):
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.env = env
        self.val_env = val_env

        if val_env is not None:
            print("[INFO] val env is different from train env, "
                  "it means you are evaluating the model's generalization capabilities.")
        else:
            self.val_env = env

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, 'Currently, only support hybrid engine'

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f'{role_worker_mapping.keys()=}'

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.validation_generations_logger = ValidationGenerationsLogger()

        if self.use_reference_policy:
            if config.algorithm.kl_ctrl.type == 'fixed':
                self.kl_ctrl = core_algos.FixedKLController(
                    kl_coef=config.algorithm.kl_ctrl.kl_coef
                )
            elif config.algorithm.kl_ctrl.type == 'adaptive':
                self.kl_ctrl = core_algos.AdaptiveKLController(
                    init_kl_coef=config.algorithm.kl_ctrl.kl_coef,
                    target_kl=config.algorithm.kl_ctrl.target_kl,
                    horizon=config.algorithm.kl_ctrl.horizon
                )
            else:
                raise NotImplementedError
        else:
            self.kl_ctrl = core_algos.FixedKLController(kl_coef=0.)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataloader()

    def _validate_config(self):
        config = self.config
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, (
            f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."
        )

        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            if mbs is None and mbs_per_gpu is None:
                raise ValueError(f"[{name}] Please set at least one of '{name}.micro_batch_size' or "
                                 f"'{name}.micro_batch_size_per_gpu'.")
            if mbs is not None and mbs_per_gpu is not None:
                raise ValueError(f"[{name}] You have set both. Remove '{name}.micro_batch_size' "
                                 f"because only '*_micro_batch_size_per_gpu' is supported.")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            check_mutually_exclusive(config.actor_rollout_ref.actor.ppo_micro_batch_size,
                                     config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                                     "actor_rollout_ref.actor")
            check_mutually_exclusive(config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                                     config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                                     "actor_rollout_ref.ref")
            check_mutually_exclusive(config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                                     config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                                     "actor_rollout_ref.rollout")

        if self.use_critic and not config.critic.use_dynamic_bsz:
            check_mutually_exclusive(config.critic.ppo_micro_batch_size,
                                     config.critic.ppo_micro_batch_size_per_gpu, "critic")

        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size,
                                     config.reward_model.micro_batch_size_per_gpu, "reward_model")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get('ulysses_sequence_parallel_size', 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        if self.use_critic and not config.critic.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get('ulysses_sequence_parallel_size', 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        if config.actor_rollout_ref.actor.strategy == 'fsdp':
            if config.actor_rollout_ref.actor.get('ulysses_sequence_parallel_size', 1) > 1 or \
               config.actor_rollout_ref.ref.get('ulysses_sequence_parallel_size', 1) > 1:
                assert config.actor_rollout_ref.model.use_remove_padding, \
                    "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == 'fsdp':
            if config.critic.get('ulysses_sequence_parallel_size', 1) > 1:
                assert config.critic.model.use_remove_padding, \
                    "When using sequence parallelism for critic, you must enable `use_remove_padding`."

        if config.data.get('val_batch_size', None) is not None:
            print("WARNING: val_batch_size is deprecated.")

        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, \
                "validation gen temperature should be greater than 0 when enabling do_sample"

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self):
        self.train_dataset = ToolRLDataset(
            parquet_files=self.config.data.train_files,
            tokenizer=self.tokenizer,
            processor=self.processor,
            prompt_key=self.config.data.prompt_key,
            image_key=self.config.data.get('image_key', 'images'),
            max_prompt_length=self.config.data.max_prompt_length,
            filter_prompts=True,
            return_raw_chat=self.config.data.get('return_raw_chat', False),
            truncation='error',
            filter_overlong_prompts=self.config.data.filter_overlong_prompts,
            tool_env=self.env,
            use_custom_tool_format_func=self.config.data.get('use_custom_tool_format_func', False),
            filter_unsafe_ir=getattr(self.config.tool, "metric_type", "size") == "time"
        )

        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get('seed', 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.train_batch_size,
            num_workers=8,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler
        )

        if self.config.trainer.get('test_freq', 1) > 0:
            self.val_dataset = ToolRLDataset(
                parquet_files=self.config.data.val_files,
                tokenizer=self.tokenizer,
                processor=self.processor,
                prompt_key=self.config.data.prompt_key,
                image_key=self.config.data.get('image_key', 'images'),
                max_prompt_length=self.config.data.max_prompt_length,
                filter_prompts=True,
                return_raw_chat=self.config.data.get('return_raw_chat', False),
                truncation='error',
                filter_overlong_prompts=self.config.data.filter_overlong_prompts,
                tool_env=self.val_env,
                use_custom_tool_format_func=self.config.data.get('use_custom_tool_format_func', False),
                filter_unsafe_ir=getattr(self.config.tool, "metric_type", "size") == "time"
            )

            self.val_dataloader = StatefulDataLoader(
                dataset=self.val_dataset,
                batch_size=len(self.val_dataset),
                num_workers=8,
                shuffle=False,
                drop_last=False,
                collate_fn=collate_fn
            )

            assert len(self.val_dataloader) == 1, \
                "Validation dataloader must have a single batch."
        else:
            self.val_dataset = None
            self.val_dataloader = None

        assert len(self.train_dataloader) >= 1

        print(f'Size of train dataloader: {len(self.train_dataloader)}')

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f'Total training steps: {self.total_training_steps}')

        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        generations_to_log = self.config.trainer.val_generations_to_log_to_wandb
        if generations_to_log == 0:
            return

        import numpy as np
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])

        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        samples = samples[:generations_to_log]
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self):
        import torch
        reward_tensor_lst = []
        turns_lst = []
        data_source_lst = []
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        gen_config = ToolGenerationConfig(
            max_turns=self.config.tool.max_turns,
            max_start_length=self.config.data.max_start_length,
            max_prompt_length=self.config.data.max_prompt_length,
            max_response_length=self.config.data.max_response_length,
            max_tool_response_length=self.config.data.max_tool_response_length,
            num_gpus=self.config.trainer.n_gpus_per_node,
            use_batch_tool_calls=self.config.tool.use_batch_tool_calls,
            tool_call_start=self.config.tool.tool_call_start,
            tool_call_end=self.config.tool.tool_call_end,
            tool_response_start=self.config.tool.tool_response_start,
            tool_response_end=self.config.tool.tool_response_end,
            tool_custom_response_template=self.config.tool.tool_custom_response_template,
        )

        generation_manager = ToolGenerationManager(
            tokenizer=self.tokenizer,
            actor_rollout_wg=self.actor_rollout_wg,
            config=gen_config,
            is_validation=True,
        )

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n,
                interleave=True
            )

            envs = [self.val_env.copy() for _ in range(len(test_batch))]

            if self.config.reward_model.enable and \
               test_batch[0].non_tensor_batch['reward_model']['style'] == 'model':
                return {}

            input_ids = test_batch.batch['input_ids']
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            if 'multi_modal_inputs' in test_batch.non_tensor_batch.keys():
                test_gen_batch = test_batch.pop(
                    batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                    non_tensor_batch_keys=['raw_prompt_ids', 'multi_modal_data', 'multi_modal_inputs'],
                )
            else:
                test_gen_batch = test_batch.pop(
                    batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                    non_tensor_batch_keys=['raw_prompt_ids'],
                )

            test_gen_batch.meta_info = {
                'eos_token_id': self.tokenizer.eos_token_id,
                'pad_token_id': self.tokenizer.pad_token_id,
                'recompute_log_prob': False,
                'do_sample': self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                'validate': True,
            }
            print(f'test_gen_batch meta info: {test_gen_batch.meta_info}')

            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(
                test_gen_batch, self.actor_rollout_wg.world_size
            )

            first_input_ids = test_gen_batch_padded.batch['input_ids'][:, -gen_config.max_start_length:].clone()

            test_output_gen_batch_padded = generation_manager.run_llm_loop(
                test_gen_batch_padded,
                envs=envs,
                initial_input_ids=first_input_ids,
            )

            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
            print('validation generation end')

            for key in test_output_gen_batch.batch.keys():
                test_output_gen_batch.batch[key] = test_output_gen_batch.batch[key].long()

            output_ids = test_output_gen_batch.batch['responses']
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)

            try:
                reward_tensor, answer_lst, format_lst = self.val_reward_fn(test_batch)
            except:
                print(f"[Error] Something wrong with the reward function")
                import traceback
                traceback.print_exc()
                print("--- Problematic Batch (first sample) ---")
                try:
                    print("Filename:", test_batch.non_tensor_batch['filename'][0])
                    response_ids = test_batch.batch['responses'][0]
                    actual_len = test_batch.batch['attention_mask'][0][-response_ids.shape[-1]:].sum().item()
                    print("Decoded Response:", self.tokenizer.decode(response_ids[:actual_len], skip_special_tokens=False))
                except Exception as e_print:
                    print(f"Error printing sample details: {e_print}")
                print("------------------------------------")
                exit()

            sample_scores.extend(answer_lst)
            reward_tensor_lst.append(reward_tensor)
            turns_lst.append(test_batch.batch['turns'])
            data_source_lst.append(
                test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0])
            )

        self._maybe_log_val_generations(
            inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores
        )

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()
        turns_tensor = torch.cat(turns_lst, dim=0).cpu()
        data_sources = np.concatenate(data_source_lst, axis=0)

        data_source_aggregates = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_aggregates:
                data_source_aggregates[data_source] = {
                    'rewards': [], 'answers': [], 'formats': [], 'turns': []
                }

            data_source_aggregates[data_source]['rewards'].append(reward_tensor[i].item())
            if i < len(answer_lst):
                data_source_aggregates[data_source]['answers'].append(answer_lst[i])
            if i < len(format_lst):
                data_source_aggregates[data_source]['formats'].append(format_lst[i])
            turn_value = turns_tensor[i]
            if isinstance(turn_value, torch.Tensor):
                turn_value = turn_value.item()
            data_source_aggregates[data_source]['turns'].append(float(turn_value))

        metric_dict = {}
        project_prefix = "val/compiler_autotuning"

        def clean_datasource_name(ds):
            if isinstance(ds, str) and ds.startswith('val-'):
                return ds[len('val-'):]
            return str(ds)

        for data_source, aggregates in data_source_aggregates.items():
            cleaned_ds_name = clean_datasource_name(data_source)
            if aggregates['rewards']:
                metric_dict[f'{project_prefix}/{cleaned_ds_name}/test_score'] = np.mean(aggregates['rewards'])
            if aggregates['answers']:
                metric_dict[f'{project_prefix}/{cleaned_ds_name}/answer_score'] = np.mean(aggregates['answers'])
            if aggregates['formats']:
                metric_dict[f'{project_prefix}/{cleaned_ds_name}/format_score'] = np.mean(aggregates['formats'])
            if aggregates['turns']:
                metric_dict[f'{project_prefix}/{cleaned_ds_name}/turns'] = np.mean(aggregates['turns'])

        return metric_dict

    def init_workers(self):
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {
            pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()
        }

        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role='actor_rollout'
            )
            self.resource_pool_to_cls[resource_pool]['actor_rollout'] = actor_rollout_cls
        else:
            raise NotImplementedError

        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.Critic], config=self.config.critic
            )
            self.resource_pool_to_cls[resource_pool]['critic'] = critic_cls

        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role='ref'
            )
            self.resource_pool_to_cls[resource_pool]['ref'] = ref_policy_cls

        if self.use_rm:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model
            )
            self.resource_pool_to_cls[resource_pool]['rm'] = rm_cls

        all_wg = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg['critic']
            self.critic_wg.init_model()

        if self.use_reference_policy:
            self.ref_policy_wg = all_wg['ref']
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg['rm']
            self.rm_wg.init_model()

        self.actor_rollout_wg = all_wg['actor_rollout']
        self.actor_rollout_wg.init_model()

    def _save_checkpoint(self):
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir,
            f'global_step_{self.global_steps}'
        )
        actor_local_path = os.path.join(local_global_step_folder, 'actor')

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(
            self.config.trainer.default_hdfs_dir, f'global_step_{self.global_steps}', 'actor'
        )
        self.actor_rollout_wg.save_checkpoint(
            actor_local_path,
            actor_remote_path,
            self.global_steps,
            remove_previous_ckpt=self.config.trainer.remove_previous_ckpt_in_save
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, 'critic')
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(
                self.config.trainer.default_hdfs_dir, f'global_step_{self.global_steps}', 'critic'
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps,
                remove_previous_ckpt=self.config.trainer.remove_previous_ckpt_in_save
            )

        dataloader_local_path = os.path.join(local_global_step_folder, 'data.pt')
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)
        dataloader_meta_path = os.path.join(local_global_step_folder, 'data_meta.json')
        with open(dataloader_meta_path, 'w') as f:
            json.dump({
                'dataset_len': len(self.train_dataset),
                'filter_unsafe_ir': bool(getattr(self.train_dataset, 'filter_unsafe_ir', False)),
            }, f, indent=2, sort_keys=True)

        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, 'latest_checkpointed_iteration.txt'
        )
        with open(local_latest_checkpointed_iteration, 'w') as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == 'disable':
            return 0

        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError('load from hdfs is not implemented yet')
        else:
            checkpoint_folder = self.config.trainer.default_local_dir
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)

        if self.config.trainer.resume_mode == 'auto':
            if global_step_folder is None:
                print('Training from scratch')
                return 0
        else:
            if not (self.config.trainer.resume_from_path and global_step_folder is not None):
                assert isinstance(self.config.trainer.resume_mode, str)
                assert 'global_step_' in self.config.trainer.resume_mode
                global_step_folder = self.config.trainer.resume_mode
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)

        print(f'Load from checkpoint folder: {global_step_folder}')

        self.global_steps = int(global_step_folder.split('global_step_')[-1])
        print(f'Setting global step to {self.global_steps}')

        actor_path = os.path.join(global_step_folder, 'actor')
        critic_path = os.path.join(global_step_folder, 'critic')

        self.actor_rollout_wg.load_checkpoint(
            actor_path,
            del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )

        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path,
                del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        dataloader_local_path = os.path.join(global_step_folder, 'data.pt')
        if os.path.exists(dataloader_local_path):
            dataloader_meta_path = os.path.join(global_step_folder, 'data_meta.json')
            current_filter_meta = {
                'dataset_len': len(self.train_dataset),
                'filter_unsafe_ir': bool(getattr(self.train_dataset, 'filter_unsafe_ir', False)),
            }
            load_dataloader_state = True
            if current_filter_meta['filter_unsafe_ir']:
                if not os.path.exists(dataloader_meta_path):
                    load_dataloader_state = False
                    print(
                        'Warning: checkpoint has no dataloader filter metadata; '
                        'skip dataloader state because unsafe IR filtering is enabled'
                    )
                else:
                    with open(dataloader_meta_path) as f:
                        saved_filter_meta = json.load(f)
                    if saved_filter_meta != current_filter_meta:
                        load_dataloader_state = False
                        print(
                            'Warning: checkpoint dataloader metadata does not match current dataset; '
                            f'skip dataloader state. checkpoint={saved_filter_meta}, '
                            f'current={current_filter_meta}'
                        )

            if load_dataloader_state:
                dataloader_state_dict = torch.load(dataloader_local_path)
                self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix='global_seqlen'):
        attention_mask = batch.batch['attention_mask']
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch['attention_mask'].view(batch_size, -1).sum(-1).tolist()
        world_size = self.actor_rollout_wg.world_size

        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst,
            k_partitions=world_size,
            equal_size=True
        )

        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)

        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst,
            partitions=global_partition_lst,
            prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def prime_norm(self, token_level_scores):
        reverse_cumsum = torch.cumsum(token_level_scores.flip(dims=[1]), dim=-1).flip(dims=[1])
        token_level_scores = token_level_scores / (reverse_cumsum.abs().max() + 1e-6)
        return token_level_scores

    def _compute_process_rewards(self, batch, envs, reward_tensor) -> torch.Tensor:
        process_rewards = torch.zeros_like(reward_tensor)

        if not self.config.algorithm.get('use_process_rewards', False):
            return process_rewards

        responses = [
            self.tokenizer.decode(resp, skip_special_tokens=False)
            for resp in batch.batch['responses']
        ]

        for i, (response, env) in enumerate(zip(responses, envs)):
            prompt_ids = batch.batch['prompts'][i]
            prompt_length = prompt_ids.shape[-1]
            valid_response_length = batch.batch['attention_mask'][i, prompt_length:].sum().item()

            env_rewards = env.rewards

            tool_call_ends = []
            pos = 0
            while True:
                pos = response.find(self.config.tool.tool_call_end, pos)
                if pos == -1:
                    break
                tool_call_ends.append(pos)
                pos += 1

            for tool_idx, end_pos in enumerate(tool_call_ends):
                if tool_idx >= len(env_rewards):
                    break

                prefix = response[:end_pos + len(self.config.tool.tool_call_end)]
                token_pos = len(self.tokenizer.encode(prefix, add_special_tokens=False)) - 1

                if token_pos < valid_response_length:
                    process_rewards[i, token_pos] = env_rewards[tool_idx]

        process_rewards = self.prime_norm(process_rewards)
        return process_rewards

    def fit(self):
        from verl.utils.tracking import Tracking
        from omegaconf import OmegaConf

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True)
        )

        self.global_steps = 0

        self._load_checkpoint()

        if self.val_reward_fn is not None and self.config.trainer.get('val_before_train', True):
            val_metrics = self._validate()
            pprint(f'Initial validation metrics: {val_metrics}')
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get('val_only', False):
                return

        self.global_steps += 1
        last_val_metrics = None

        gen_config = ToolGenerationConfig(
            max_turns=self.config.tool.max_turns,
            max_start_length=self.config.data.max_start_length,
            max_prompt_length=self.config.data.max_prompt_length,
            max_response_length=self.config.data.max_response_length,
            max_tool_response_length=self.config.data.max_tool_response_length,
            num_gpus=self.config.trainer.n_gpus_per_node,
            use_batch_tool_calls=self.config.tool.use_batch_tool_calls,
            tool_call_start=self.config.tool.tool_call_start,
            tool_call_end=self.config.tool.tool_call_end,
            tool_response_start=self.config.tool.tool_response_start,
            tool_response_end=self.config.tool.tool_response_end,
            tool_custom_response_template=self.config.tool.tool_custom_response_template,
        )

        generation_manager = ToolGenerationManager(
            tokenizer=self.tokenizer,
            actor_rollout_wg=self.actor_rollout_wg,
            config=gen_config,
        )

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                batch: DataProto = DataProto.from_single_dict(batch_dict)

                batch.non_tensor_batch['uid'] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))],
                    dtype=object
                )

                batch = batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n_repeat,
                    interleave=True
                )

                envs = [self.env.copy() for _ in range(len(batch))]

                if 'multi_modal_inputs' in batch.non_tensor_batch.keys():
                    gen_batch = batch.pop(
                        batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                        non_tensor_batch_keys=['raw_prompt_ids', 'multi_modal_data', 'multi_modal_inputs'],
                    )
                else:
                    gen_batch = batch.pop(
                        batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                        non_tensor_batch_keys=['raw_prompt_ids'],
                    )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer('step', timing_raw):
                    first_input_ids = gen_batch.batch['input_ids'][:, -gen_config.max_start_length:].clone().long()

                    with _timer('gen', timing_raw):
                        final_gen_batch_output = generation_manager.run_llm_loop(
                            gen_batch=gen_batch,
                            envs=envs,
                            initial_input_ids=first_input_ids,
                        )

                    turns = final_gen_batch_output.batch.get('turns')
                    responses = final_gen_batch_output.batch.get('responses')
                    response_token_counts = None
                    if responses is not None:
                        response_token_counts = (responses != self.tokenizer.pad_token_id).sum(dim=-1).tolist()
                    _append_probe_summary({
                        "event": "rollout_summary",
                        "global_step": self.global_steps,
                        "trajectory_count": len(envs),
                        "gen_elapsed_s": timing_raw.get("gen"),
                        "n_repeat": self.config.actor_rollout_ref.rollout.n_repeat,
                        "train_batch_size": self.config.data.train_batch_size,
                        "max_turns": self.config.tool.max_turns,
                        "trajectories": [
                            {
                                "trajectory_index": i,
                                "turns": int(turns[i].item()) if turns is not None else None,
                                "response_tokens": int(response_token_counts[i]) if response_token_counts is not None else None,
                                "tool_call_count": len(env.tool_history),
                                "tools": [
                                    {
                                        "tool": call.get("tool"),
                                        "elapsed_s": call.get("elapsed_s"),
                                        "args": call.get("args"),
                                    }
                                    for call in env.tool_history
                                ],
                            }
                            for i, env in enumerate(envs)
                        ],
                    })

                    for key in final_gen_batch_output.batch.keys():
                        final_gen_batch_output.batch[key] = final_gen_batch_output.batch[key].long()

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer('gen_max', timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info['do_sample'] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))
                            batch.batch['reward_baselines'] = reward_baseline_tensor
                            del gen_baseline_batch, gen_baseline_output

                    batch = batch.union(final_gen_batch_output)

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info['global_token_num'] = torch.sum(
                        batch.batch['attention_mask'], dim=-1
                    ).tolist()

                    with _timer('old_log_prob', timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        batch = batch.union(old_log_prob)

                    for key in batch.batch.keys():
                        if key != 'old_log_probs':
                            batch.batch[key] = batch.batch[key].long()

                    if self.use_reference_policy:
                        with _timer('ref', timing_raw):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_critic:
                        with _timer('values', timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer('adv', timing_raw):
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        reward_tensor, answer_lst, format_lst = self.reward_fn(batch)

                        process_rewards = self._compute_process_rewards(batch, envs, reward_tensor)

                        if self.config.algorithm.get('use_process_rewards', False):
                            reward_tensor = reward_tensor + process_rewards

                        batch.batch['token_level_scores'] = reward_tensor
                        batch.batch['answer_scores'] = torch.tensor(answer_lst)
                        batch.batch['format_scores'] = torch.tensor(format_lst)
                        batch.batch['process_rewards'] = process_rewards

                        if not self.config.actor_rollout_ref.actor.get('use_kl_loss', False):
                            batch, kl_metrics = apply_kl_penalty(
                                batch,
                                kl_ctrl=self.kl_ctrl,
                                kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch['token_level_rewards'] = batch.batch['token_level_scores']

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n
                        )

                    if self.use_critic:
                        with _timer('update_critic', timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info['metrics'])
                        metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with _timer('update_actor', timing_raw):
                            batch, metrics = self._create_loss_mask(batch, metrics)

                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info['metrics'])
                        metrics.update(actor_output_metrics)

                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and \
                       (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer('testing', timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with _timer('save_checkpoint', timing_raw):
                            self._save_checkpoint()

                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f'Final validation metrics: {last_val_metrics}')
                    return

                self.global_steps += 1

    def _create_loss_mask(self, batch: DataProto, metrics: dict) -> Tuple[DataProto, dict]:
        response_length = batch.batch['responses'].shape[-1]
        response_mask = batch.batch['attention_mask'][:, -response_length:]

        loss_mask = torch.ones_like(response_mask)

        responses = [
            self.tokenizer.decode(resp, skip_special_tokens=False)
            for resp in batch.batch['responses']
        ]

        start_tag = "<|im_start|>user\n<tool_response>"
        end_tag = "</tool_response><|im_end|>\n<|im_start|>assistant"

        for i, response in enumerate(responses):
            start_positions = [m.start() for m in re.finditer(re.escape(start_tag), response)]
            end_positions = [m.start() + len(end_tag) for m in re.finditer(re.escape(end_tag), response)]

            for start, end in zip(start_positions, end_positions):
                prefix_to_start = response[:start]
                state_section = response[start:end]

                start_tokens = self.tokenizer.encode(prefix_to_start, add_special_tokens=False)
                state_tokens = self.tokenizer.encode(state_section, add_special_tokens=False)

                start_token_pos = len(start_tokens)
                end_token_pos = start_token_pos + len(state_tokens)

                loss_mask[i, start_token_pos:end_token_pos] = 0

            loss_mask = loss_mask * response_mask
            batch.batch['loss_mask'] = loss_mask

            metrics.update({
                'state_tokens/total': loss_mask.sum().item(),
                'state_tokens/mean': loss_mask.sum().item() / len(responses),
                'state_tokens/coverage': (loss_mask.sum() / response_mask.sum()).item(),
            })

        return batch, metrics
