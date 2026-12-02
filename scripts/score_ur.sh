#!/usr/bin/env bash
# Score every image under a sample root with UnifiedReward-7b-v1.5, served by sglang on one GPU.
#   bash scripts/score_ur.sh <gpu> <sample root> [port]
set -uo pipefail
GPU=$1; ROOT=$2; PORT=${3:-17220}
cd "$(dirname "${BASH_SOURCE[0]}")/.." && source scripts/env.sh
mkdir -p runs/logs
export CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
PATH=$PWD/.venv-sglang04/bin:$PATH .venv-sglang04/bin/python -m sglang.launch_server \
    --model-path "$COMPOSEOPD_MODELS/UnifiedReward-7b-v1.5" --served-model-name UnifiedReward-7b-v1.5 --api-key flowgrpo \
    --port "$PORT" --chat-template chatml-llava --mem-fraction-static 0.5 > "runs/logs/sglang_ur_$PORT.log" 2>&1 &
SERVER=$!
for _ in $(seq 120); do curl -sf -H "Authorization: Bearer flowgrpo" "http://127.0.0.1:$PORT/v1/models" > /dev/null && break; sleep 10; done
.venv-eval/bin/python scripts/sd3/score_images.py --root "$ROOT" --metrics unifiedreward \
    --ur_url "http://127.0.0.1:$PORT/v1" --out_name scores_ur
kill $SERVER; wait $SERVER 2>/dev/null
