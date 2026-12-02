#!/usr/bin/env bash
# Download one Hugging Face repo (diffusers layout) into a local directory; gated repos need `huggingface-cli login` first.
#   bash scripts/download_model.sh stabilityai/stable-diffusion-3.5-medium models/stable-diffusion-3.5-medium
set -euo pipefail
REPO=$1; DEST=$2
cd "$(dirname "${BASH_SOURCE[0]}")/.." && source scripts/env.sh
.venv/bin/python - "$REPO" "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1:3]
path = snapshot_download(
    repo, local_dir=dest, max_workers=4,
    # diffusers layout only: skip the single-file checkpoints, ComfyUI encoders and fp16 duplicates
    ignore_patterns=["sd3.5_large.safetensors", "sd3.5_medium.safetensors", "text_encoders/*", "*.fp16.*", "*.fp16-*", "*fp16.json"],
)
print("done:", path)
PY
