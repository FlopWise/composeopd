#!/usr/bin/env bash
# Download the public models used in the paper into $COMPOSEOPD_MODELS, skipping those already present.
#   bash scripts/download_models.sh            # base, DiffusionOPD teachers (setting 2), all scorers, the VLM judge
#   bash scripts/download_models.sh setting1   # also the Flow-GRPO experts of setting 1 and the DeQA expert
#   bash scripts/download_models.sh published  # also the published students Self-OPD, DreOPD and Flow-OPD
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
M=$COMPOSEOPD_MODELS
mkdir -p "$M"
get() {  # <repo> <dir name>
  if [[ -f $M/$2/.complete ]]; then echo "have $2"; return; fi
  bash scripts/download_model.sh "$1" "$M/$2" && touch "$M/$2/.complete"
}
get stabilityai/stable-diffusion-3.5-medium stable-diffusion-3.5-medium
get quanhaol/DiffusionOPD DiffusionOPD
get yuvalkirstain/PickScore_v1 PickScore_v1
get laion/CLIP-ViT-H-14-laion2B-s32B-b79K CLIP-ViT-H-14-laion2B-s32B-b79K
get zai-org/ImageReward ImageReward
get CodeGoat24/UnifiedReward-7b-v1.5 UnifiedReward-7b-v1.5
get google/siglip-so400m-patch14-384 siglip-so400m-patch14-384
get zhiyuanyou/DeQA-Score-Mix3 DeQA-Score-Mix3
get facebook/dinov2-giant dinov2-giant
if [[ ! -f $M/HPSv2/HPS_v2.1_compressed.pt ]]; then  # HPSv2.1: only the compressed v2.1 checkpoint is used
  .venv/bin/python -c "from huggingface_hub import hf_hub_download as d; print(d('xswu/HPSv2', 'HPS_v2.1_compressed.pt', local_dir='$M/HPSv2'))"
fi
get Qwen/Qwen3-VL-32B-Instruct Qwen3-VL-32B-Instruct
if [[ ${1:-} == published ]]; then
  get ShiyiZhang/Self-OPD Self-OPD; get Sleepy1231/DreOPD DreOPD; get CostaliyA/Flow-OPD Flow-OPD
fi
if [[ ${1:-} == setting1 ]]; then
  for k in GenEval Text PickScore; do get jieliu/SD3.5M-FlowGRPO-$k SD3.5M-FlowGRPO-$k; done
  get CostaliyA/SD3.5M-FlowGRPO-Deqa-Mix SD3.5M-FlowGRPO-Deqa-Mix
fi
echo done
