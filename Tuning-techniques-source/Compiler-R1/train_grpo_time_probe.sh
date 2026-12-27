#!/bin/bash
set -u

source /data/ningran/anaconda3/etc/profile.d/conda.sh && conda activate Compiler-R1

export PROJECT_ROOT=/data/ningran/autotuning-size-techniques/Compiler-R1
cd $PROJECT_ROOT

export PYTHONPATH=${PROJECT_ROOT}/verl/
export VLLM_ATTENTION_BACKEND=XFORMERS
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RAY_memory_usage_threshold=0.99

export LLVM_IR_DIR=/data/ningran/autotuning-size-techniques/time_dataset/ll/
export TIME_GA_POPULATION_SIZE=${TIME_GA_POPULATION_SIZE:-8}
export TIME_GA_GENERATIONS=${TIME_GA_GENERATIONS:-2}

SFT_CKPT=${PROJECT_ROOT}/model_save/cold_start_model/7B/global_step_80

LOG=logs/step3b_grpo_time_probe_$(date +%Y%m%d_%H%M%S).log
mkdir -p logs
echo "Log: $LOG"
echo "Start: $(date)"
echo "LLVM_IR_DIR = $LLVM_IR_DIR"
echo "SFT_CKPT    = $SFT_CKPT"

python3 -m agent_r1.src.main_agent \
  algorithm.adv_estimator=grpo \
  data.train_files=./dataset/rl_time/train.parquet \
  data.train_batch_size=2 data.max_prompt_length=4096 data.max_response_length=1024 data.max_start_length=4096 data.max_tool_response_length=1024 \
  actor_rollout_ref.model.path=$SFT_CKPT \
  +actor_rollout_ref.model.torch_dtype=bfloat16 +actor_rollout_ref.model.attn_implementation=flash_attention_2 \
  actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  +actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 actor_rollout_ref.rollout.n_repeat=1 actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.fsdp_config.param_offload=False \
  algorithm.kl_ctrl.kl_coef=0.001 trainer.critic_warmup=0 "trainer.logger=[console]" \
  trainer.project_name=compiler_autotuning_qwen trainer.experiment_name=grpo-time-probe-Qwen2.5-7B-Instruct \
  trainer.n_gpus_per_node=2 trainer.nnodes=1 trainer.save_freq=-1 \
  trainer.test_freq=-1 \
  trainer.total_epochs=1 trainer.val_before_train=False \
  tool.env='optimizer' \
  tool.metric_type=time \
  tool.max_turns=2 \
  trainer.total_training_steps=1 \
  "$@" \
  2>&1 | tee $LOG
EXIT=${PIPESTATUS[0]}
echo "===== EXIT $EXIT at $(date) ====="
exit $EXIT
