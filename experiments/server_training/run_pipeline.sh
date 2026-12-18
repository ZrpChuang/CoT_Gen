#!/bin/bash
# End-to-end server pipeline: rollout -> LoRA SFT -> eval_100 -> push results to exp/server-training
set -euo pipefail

RUN_NAME="${RUN_NAME:-2026-12-18_qwen3.5-397b-a17b_2k}"
PROVIDER="${PROVIDER:-fal}"
TEACHER_MODEL="${TEACHER_MODEL:-qwen/qwen3.5-397b-a17b}"
GPU_ID="${GPU_ID:-5}"
LR="${LR:-1e-5}"

PY="$HOME/miniconda3/envs/cot/bin/python"
REPO="$HOME/workspace/zrp/CoT_Gen"
DATA_DIR="$HOME/tmp_cache/data/$RUN_NAME"
RUN_DIR="$HOME/tmp_cache/runs/$RUN_NAME"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_HOME="$HOME/tmp_cache/hf"
export TORCH_HOME="$HOME/tmp_cache/torch"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== [1/4] Teacher Rollout ($RUN_NAME) $(date) ==="
$PY -u "$REPO/experiments/server_training/01_rollout_teacher.py" \
  --provider "$PROVIDER" \
  --model "$TEACHER_MODEL" \
  --prompts "$DATA_DIR/prompts_2k.jsonl" \
  --out-dir "$DATA_DIR" \
  --limit 2000 --max-out 16384 --workers 16

echo "=== [2/4] LoRA SFT on GPU $GPU_ID $(date) ==="
$PY -u "$REPO/experiments/server_training/02_train_lora.py" \
  --model-dir "$HOME/tmp_cache/models/Qwen3.5-9B" \
  --data "$DATA_DIR/sft_train.jsonl" \
  --out-dir "$RUN_DIR" \
  --lr "$LR" --epochs 1 --max-seq-len 8192 --grad-accum 32 \
  --wandb-project cot-analyse \
  --wandb-entity zrpchuang-south-china-university-of-technology \
  --wandb-run-name "$RUN_NAME"

echo "=== [3/4] Eval 100 on GPU $GPU_ID $(date) ==="
$PY -u "$REPO/experiments/server_training/03_eval_100_local.py" \
  --run-name "$RUN_NAME" \
  --base-dir "$HOME/tmp_cache/models/Qwen3.5-9B" \
  --lora-dir "$RUN_DIR/lora" \
  --work-dir "$RUN_DIR/eval_100" \
  --benches ifeval multi_challenge arena_hard_v2

echo "=== [4/4] Git Commit & Push to exp/server-training $(date) ==="
cd "$REPO"
git add "experiments/server_training/results/$RUN_NAME" "docs/conclusions/${RUN_NAME}_eval100.md"
git commit -m "exp($RUN_NAME): add 2k rollout training and eval_100 results" || true
git push origin exp/server-training
echo "=== PIPELINE_ALL_DONE $(date) ==="
