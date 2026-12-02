#!/usr/bin/env bash
# Run a Python script of the main env (.venv) on one GPU, logging to runs/logs/<tag>.log.
#   bash scripts/run_gpu.sh <gpu id> <tag> <script.py> [args...]
set -uo pipefail
GPU=$1; TAG=$2; shift 2
cd "$(dirname "${BASH_SOURCE[0]}")/.." && source scripts/env.sh
mkdir -p runs/logs
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python "$@" >> "runs/logs/${TAG}.log" 2>&1
