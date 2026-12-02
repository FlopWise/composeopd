#!/usr/bin/env bash
# Scoring env (.venv-eval) with the Flow-GRPO / DiffusionOPD scorers: GenEval (mmdet 2.x mask2former + open_clip ViT-L-14),
# OCR (PaddleOCR 2.9.1), PickScore, ImageReward, HPSv2.1, and LPIPS for scripts/sd3/diversity.py. torch 2.0.1 + cu118
# (mmcv-full 1.7.2) runs on sm_80 / sm_86 / sm_89 GPUs such as the A100.
set -euxo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
EXT=$PWD/third_party
bash scripts/setup_third_party.sh
uv venv .venv-eval --python 3.10 --allow-existing
source .venv-eval/bin/activate
uv pip install "torch==2.0.1" "torchvision==0.15.2" --index-url https://download.pytorch.org/whl/cu118
uv pip install "numpy<2" "setuptools<70" wheel
uv pip install "mmcv-full==1.7.2" -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
uv pip install -e "$EXT/mmdetection" --no-build-isolation
uv pip install "open_clip_torch<3" clip-benchmark "transformers==4.46.3" image-reward "timm==0.6.13" fairscale \
    "paddlepaddle==2.6.2" "paddleocr==2.9.1" python-Levenshtein pillow tqdm ftfy regex lpips \
    "clip @ git+https://github.com/openai/CLIP.git"
uv pip install "diffusers==0.27.2" "huggingface_hub<0.26"
python -c "import torch, mmcv, mmdet, open_clip, paddleocr, ImageReward, lpips; print('ok', torch.__version__, mmcv.__version__)"
bash scripts/apply_lock.sh .venv-eval eval
