# Settings sourced by every script after it cd's to the repository root:
#   source scripts/env.sh
# Override any variable by exporting it first.
export COMPOSEOPD_MODELS=${COMPOSEOPD_MODELS:-$PWD/models}   # model weights (scripts/download_models.sh)
export HF_HOME=${HF_HOME:-$PWD/.cache/huggingface}
export TORCH_HOME=${TORCH_HOME:-$PWD/.cache/torch}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$PWD/.cache/matplotlib}
# torch build for the main env; pick the CUDA version your driver supports
export COMPOSEOPD_TORCH_INDEX=${COMPOSEOPD_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
# training env: torch 2.6 as in DiffusionOPD; Blackwell GPUs (sm_100) need torch >= 2.7 with CUDA 12.8, e.g.
#   export COMPOSEOPD_OPD_TORCH="torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128"
export COMPOSEOPD_OPD_TORCH=${COMPOSEOPD_OPD_TORCH:-"torch==2.6.0 torchvision==0.21.0"}
# flashinfer (sglang, used to serve UnifiedReward) compiles kernels with nvcc from CUDA_HOME
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
