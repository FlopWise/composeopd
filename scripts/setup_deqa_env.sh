#!/usr/bin/env bash
# DeQA-Score env (.venv-deqa) for scripts/sd3/score_deqa.py: the checkpoint's remote code (mPLUG-Owl2) needs
# transformers 4.36.1 with torch 2.1.2.
set -euxo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
uv venv .venv-deqa --python 3.10 --allow-existing
source .venv-deqa/bin/activate
uv pip install "torch==2.1.2" "torchvision==0.16.2"
uv pip install "transformers==4.36.1" "accelerate==0.26.1" "numpy<2" icecream protobuf sentencepiece pillow einops
bash scripts/apply_lock.sh .venv-deqa deqa
