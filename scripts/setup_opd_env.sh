#!/usr/bin/env bash
# Training env (.venv-opd, Python 3.10) with DiffusionOPD's pins (diffusers 0.33.1 / peft 0.10 / transformers 4.40), without
# the compile-heavy extras (flash-attn, deepspeed, xformers, bitsandbytes) that opd/train_opd.py does not import.
set -euxo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
ROOT=$PWD
bash scripts/setup_third_party.sh
uv venv .venv-opd --python 3.10 --allow-existing
source .venv-opd/bin/activate
# shellcheck disable=SC2086
uv pip install $COMPOSEOPD_OPD_TORCH
uv pip install "transformers==4.40.0" "tokenizers==0.19.1" "accelerate==1.4.0" "diffusers==0.33.1" "peft==0.10.0" \
    "huggingface-hub==0.29.1" "numpy==1.26.4" "scipy==1.15.2" "pillow==10.4.0" "wandb==0.18.7" "tqdm==4.67.1" \
    "matplotlib==3.10.0" "einops==0.8.1" "pydantic==2.10.6" absl-py ml_collections sentencepiece protobuf
# flow_grpo (from DiffusionOPD) has no __init__.py, so expose it through a .pth file
echo "$ROOT/third_party/DiffusionOPD" > .venv-opd/lib/python3.10/site-packages/diffusionopd.pth
python -c "import torch, diffusers, peft, transformers, accelerate, flow_grpo; print('ok', torch.__version__, diffusers.__version__, peft.__version__)"
bash scripts/apply_lock.sh .venv-opd opd
