#!/usr/bin/env bash
# Main env (.venv, Python 3.12): composed sampling and the probe (scripts/sd3/*), the toy study, tests.
set -euxo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
uv venv .venv --python 3.12 --allow-existing
source .venv/bin/activate
uv pip install "torch==2.14.0" "torchvision" --index-url "$COMPOSEOPD_TORCH_INDEX"
uv pip install -e ".[dev,sd3]" "diffusers==0.40.0" "peft==0.21.0" "transformers==5.17.0" "accelerate==1.15.0"
python -c "import torch, diffusers, peft, transformers; print('ok', torch.__version__, diffusers.__version__, peft.__version__)"
bash scripts/apply_lock.sh .venv main
