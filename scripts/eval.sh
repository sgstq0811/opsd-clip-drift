#!/bin/bash
# Avg@12 of the base model or of a LoRA checkpoint on one benchmark (thinking mode, temperature 1.0, 38,912 new tokens).
# Usage: GPU=0 bash scripts/eval.sh DATASET OUTPUT_JSON [CHECKPOINT_DIR]
#   DATASET: aime24 | aime25 | hmmt25 (test) | aime22 | aime23 (held-out; need data/prepare_data.py)
# The log ends with a line "Avg@12: xx.x%".
set -euo pipefail
D=$1; OUTF=$(realpath -m "$2"); CK=${3:-}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CODE=${OPSD_CODE:-$ROOT/OPSD}
export OPSD_DATA=$(realpath "${OPSD_DATA:-$ROOT/data_cache}")
ARGS=()
[ -n "$CK" ] && ARGS=(--checkpoint_dir "$(realpath "$CK")")
cd "$CODE/eval"
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=${GPU:-0} python evaluate_math.py --base_model ${OPSD_BASE_MODEL:-Qwen/Qwen3-1.7B} \
  "${ARGS[@]}" --dataset "$D" --val_n 12 --temperature 1.0 --tensor_parallel_size 1 --output_file "$OUTF"
