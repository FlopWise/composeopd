#!/usr/bin/env bash
# Third-party code and reward checkpoints (not included):
#   third_party/DiffusionOPD   training prompts (dataset/*), the flow_grpo package and the GenEval scorer (Apache-2.0)
#   third_party/mmdetection    mmdet 2.x for the GenEval scorer
#   reward_ckpts/              HPSv2.1 (linked from $COMPOSEOPD_MODELS) and the mask2former weights
set -euxo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
ROOT=$PWD; EXT=$ROOT/third_party
DOPD_COMMIT=0c85bf0193
mkdir -p "$EXT" reward_ckpts
if [ ! -d "$EXT/DiffusionOPD" ]; then
  git clone -q https://github.com/ali-vilab/DiffusionOPD.git "$EXT/DiffusionOPD"
  git -C "$EXT/DiffusionOPD" checkout -q $DOPD_COMMIT
fi
[ -d "$EXT/mmdetection" ] || git clone -q -b 2.x --depth 1 https://github.com/open-mmlab/mmdetection.git "$EXT/mmdetection"
ln -sfn "$ROOT/reward_ckpts" "$EXT/DiffusionOPD/reward_ckpts"
ln -sfn "$COMPOSEOPD_MODELS/HPSv2/HPS_v2.1_compressed.pt" reward_ckpts/HPS_v2.1_compressed.pt
M2F=mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth
[ -f reward_ckpts/$M2F ] || curl -sSL -o reward_ckpts/$M2F \
  https://download.openmmlab.com/mmdetection/v2.0/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco/$M2F
