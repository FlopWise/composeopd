#!/usr/bin/env bash
# Sample a trained student on the test prompts (40 steps, CFG 4.5; the initial noise depends only on the prompt index, so
# every model sees the same noise) and score it with the training rewards, ImageReward and HPSv2.1.
#   bash scripts/eval_student.sh <gpu> <run name> <epoch> [prompts per set, default 512]
# EVAL_SETS="drawbench200" restricts sampling and scoring to those prompt sets (merged into the existing scores).
set -uo pipefail
GPU=$1; RUN=$2; EP=$3; N=${4:-512}; SETS=${EVAL_SETS:-}
SET_ARGS=(); SCORE_ARGS=()
[[ -n $SETS ]] && SET_ARGS=(--sets $SETS) && SCORE_ARGS=(--sets $SETS --merge)
cd "$(dirname "${BASH_SOURCE[0]}")/.." && source scripts/env.sh
CKPT=runs/opd/$RUN/checkpoints/checkpoint-$EP/lora
OUT=runs/sd3/students/${RUN}_ep${EP}
bash scripts/run_gpu.sh "$GPU" "eval_${RUN}_ep${EP}" scripts/sd3/compose_sample.py \
    --teacher "student=$CKPT" --modes teacher:student --n "$N" --bs 16 --out "$OUT" "${SET_ARGS[@]}"
CUDA_VISIBLE_DEVICES=$GPU .venv-eval/bin/python scripts/sd3/score_images.py --root "$OUT" \
    --metrics pickscore imagereward ocr geneval hpsv2 --ocr_workers 16 --out_name scores "${SCORE_ARGS[@]}"
