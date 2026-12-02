#!/usr/bin/env bash
# Pin a venv to its lock file (envs/locks/<name>.txt, `uv pip freeze` of the envs that produced the results). Run at the end
# of each setup script, after the builds that need a special index (torch, mmcv-full) are in place.
#   bash scripts/apply_lock.sh <venv dir> <lock name>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
VENV=$1; LOCK=envs/locks/$2.txt
[[ -f $LOCK ]] || { echo "no lock $LOCK, skipping"; exit 0; }
VIRTUAL_ENV=$PWD/$VENV uv pip install --no-deps --index-strategy unsafe-best-match -r "$LOCK" \
    --extra-index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://download.pytorch.org/whl/cu128 \
    --extra-index-url https://download.pytorch.org/whl/cu118 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
echo "locked $VENV to $LOCK"
