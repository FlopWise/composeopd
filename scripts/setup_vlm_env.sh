#!/usr/bin/env bash
# Two VLM envs:
#   .venv-sglang04  sglang 0.4.6.post5 serving UnifiedReward-7b-v1.5 (the version Flow-GRPO and DiffusionOPD use)
#   .venv-sglang    the Qwen3-VL-32B judge and text reader with the transformers backend (vlm_judge.py --backend hf)
#   bash scripts/setup_vlm_env.sh [sglang04|judge]     # default: both
set -euxo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
if [[ ${1:-all} != judge ]]; then
  uv venv .venv-sglang04 --python 3.10 --allow-existing
  VIRTUAL_ENV=$PWD/.venv-sglang04 uv pip install "sglang[all]==0.4.6.post5" "compressed-tensors<0.10"
  bash scripts/apply_lock.sh .venv-sglang04 sglang04
fi
if [[ ${1:-all} != sglang04 ]]; then
  uv venv .venv-sglang --python 3.10 --allow-existing
  VIRTUAL_ENV=$PWD/.venv-sglang uv pip install "torch==2.9.1" "torchvision==0.24.1" --index-url https://download.pytorch.org/whl/cu128
  VIRTUAL_ENV=$PWD/.venv-sglang uv pip install "transformers==4.57.1" accelerate pillow numpy
  # cuDNN 9.10 (shipped with torch 2.9.1) makes Qwen3-VL's Conv3d patch embedding very slow; 9.16 fixes it
  VIRTUAL_ENV=$PWD/.venv-sglang uv pip install "nvidia-cudnn-cu12==9.16.0.29"
  bash scripts/apply_lock.sh .venv-sglang sglang
fi
