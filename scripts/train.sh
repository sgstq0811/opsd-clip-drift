#!/bin/bash
# Train OPSD with LoRA (the official recipe unless overridden).
# Usage: GPUS=0,1,2,3 GA=2 bash scripts/train.sh RUN_NAME [extra opsd_train.py arguments]
# Environment:
#   OPSD_CODE        patched OPSD checkout (default ./OPSD, created by setup.sh)
#   OPSD_DATA        data directory from data/prepare_data.py (default ./data_cache)
#   OPSD_BASE_MODEL  base model (default Qwen/Qwen3-1.7B; use Qwen/Qwen3-4B for the 4B runs)
#   OPSD_OUT         output directory (default ./out)
#   GPUS, NPROC      visible GPUs and number of processes (default 0,1,2,3 and 4)
#   GA               gradient accumulation (default 2; effective batch = NPROC x per-device batch x GA = 32)
#   PORT             accelerate main process port (default 29500)
# Later arguments override earlier ones, e.g. --learning_rate 1.6666667e-6 for lr/3.
set -euo pipefail
N=$1; shift
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CODE=${OPSD_CODE:-$ROOT/OPSD}
export OPSD_DATA=$(realpath "${OPSD_DATA:-$ROOT/data_cache}")
OUT=$(realpath -m "${OPSD_OUT:-$ROOT/out}")
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3} WANDB_MODE=${WANDB_MODE:-offline} TRL_EXPERIMENTAL_SILENCE=1
mkdir -p "$OUT"
cd "$CODE"
accelerate launch --config_file accelerate.yaml --num_processes ${NPROC:-4} --gradient_accumulation_steps ${GA:-2} \
  --main_process_port ${PORT:-29500} opsd_train.py \
  --model_name_or_path ${OPSD_BASE_MODEL:-Qwen/Qwen3-1.7B} --learning_rate 5e-6 --max_grad_norm 0.1 \
  --per_device_train_batch_size 4 --gradient_checkpointing --gradient_accumulation_steps ${GA:-2} \
  --output_dir "$OUT/" --run_config "$N" --max_steps 300 --num_train_epochs 30 --max_completion_length 1024 \
  --save_steps 50 --logging_steps 2 --attn_implementation flash_attention_2 --torch_dtype bfloat16 --max_length 20000 \
  --beta 0 --use_vllm --vllm_mode colocate --vllm_gpu_memory_utilization 0.6 --vllm_tensor_parallel_size 1 \
  --use_peft --lora_r 64 --lora_alpha 128 --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
  --temperature 1.1 --top_p 0.95 --top_k 20 --lmbda 1 --fixed_teacher --jsd_clip_mode vocab --jsd_token_clip 0.05 \
  --wandb_project OPSD "$@"
