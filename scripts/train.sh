#!/usr/bin/env bash
# Train one OPD student with a config from opd/config.py; checkpoints go to runs/opd/<run name>/checkpoints.
#   bash scripts/train.sh <gpu list, e.g. 0 or 0,1,2> <config name, e.g. dopdS_zooB_s1_1g> [port]
# Configs ending in _1g use one GPU, those ending in _3g three; both see 27 prompts and take one optimizer step per epoch.
set -uo pipefail
GPUS=$1; CFG=$2; PORT=${3:-29500}
cd "$(dirname "${BASH_SOURCE[0]}")/.." && source scripts/env.sh
mkdir -p runs/logs runs/opd
export CUDA_VISIBLE_DEVICES=$GPUS WANDB_MODE=disabled PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)
.venv-opd/bin/accelerate launch --num_machines 1 --num_processes "$NPROC" --mixed_precision fp16 --main_process_port "$PORT" \
    opd/train_opd.py --config "opd/config.py:$CFG" >> "runs/logs/train_${CFG}.log" 2>&1
