#!/bin/bash
set -u

source /data/ningran/anaconda3/etc/profile.d/conda.sh && conda activate Compiler-R1

export PROJECT_ROOT=/data/ningran/autotuning-size-techniques/Compiler-R1
cd "$PROJECT_ROOT"

export PYTHONPATH=${PROJECT_ROOT}/verl/
export VLLM_ATTENTION_BACKEND=XFORMERS
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2,3}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RAY_memory_usage_threshold=${RAY_memory_usage_threshold:-0.99}
export LLVM_IR_DIR=${LLVM_IR_DIR:-/data/ningran/autotuning-size-techniques/time_dataset/ll/}
export TIME_GA_MAX_WORKERS=${TIME_GA_MAX_WORKERS:-64}

unset TIME_GA_POPULATION_SIZE
unset TIME_GA_GENERATIONS

TS=$(date +%Y%m%d_%H%M%S)
export TIME_METRIC_CACHE_DIR=${TIME_METRIC_CACHE_DIR:-/tmp/compiler_r1_time_metric_cache_formal_40step_ga64_${TS}}
export TOOL_TIMING_LOG=${TOOL_TIMING_LOG:-logs/time_formal_40step_ga64_tool_timing_${TS}.jsonl}
export ROLLOUT_SUMMARY_LOG=${ROLLOUT_SUMMARY_LOG:-logs/time_formal_40step_ga64_rollout_summary_${TS}.jsonl}

SFT_CKPT=${PROJECT_ROOT}/model_save/cold_start_model/7B/global_step_80
LOG=${LOG:-logs/step3b_grpo_formal_time_${TS}.log}
mkdir -p logs

echo "Log: $LOG"
echo "Start: $(date)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "TIME_GA_MAX_WORKERS=$TIME_GA_MAX_WORKERS"
echo "TIME_GA_POPULATION_SIZE=${TIME_GA_POPULATION_SIZE-<default 100>}"
echo "TIME_GA_GENERATIONS=${TIME_GA_GENERATIONS-<default 10>}"
echo "TIME_METRIC_CACHE_DIR=$TIME_METRIC_CACHE_DIR"
echo "TOOL_TIMING_LOG=$TOOL_TIMING_LOG"
echo "ROLLOUT_SUMMARY_LOG=$ROLLOUT_SUMMARY_LOG"
echo "LLVM_IR_DIR=$LLVM_IR_DIR"
echo "SFT_CKPT=$SFT_CKPT"

python3 -m agent_r1.src.main_agent \
  algorithm.adv_estimator=grpo \
  data.train_files=./dataset/rl_time/train.parquet \
  data.train_batch_size=64 data.max_prompt_length=4096 data.max_response_length=4096 data.max_start_length=4096 data.max_tool_response_length=4096 \
  actor_rollout_ref.model.path=$SFT_CKPT \
  +actor_rollout_ref.model.torch_dtype=bfloat16 +actor_rollout_ref.model.attn_implementation=flash_attention_2 \
  actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=4 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  +actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 actor_rollout_ref.rollout.n_repeat=5 actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 actor_rollout_ref.ref.fsdp_config.param_offload=False \
  algorithm.kl_ctrl.kl_coef=0.001 trainer.critic_warmup=0 "trainer.logger=[console]" \
  trainer.project_name=compiler_autotuning_qwen trainer.experiment_name=grpo-time-Qwen2.5-7B-Instruct \
  trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.save_freq=1 \
  trainer.test_freq=-1 \
  trainer.total_epochs=4 trainer.val_before_train=False \
  tool.env=optimizer \
  tool.metric_type=time \
  trainer.total_training_steps=40 \
  2>&1 | tee "$LOG"
EXIT=${PIPESTATUS[0]}
echo "===== EXIT $EXIT at $(date) ====="
exit $EXIT
