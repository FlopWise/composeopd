#!/usr/bin/env bash
# The inference-only probe of Algorithm 1 for one teacher set: sample each receiver's own model alone (route) and with
# gamma * one donor's delta for gamma in {0.25, 0.5, 1}, on the 128 held-out training prompts of each domain, score the
# receiver's own reward, HPSv2.1 and UnifiedReward, and select gamma per (receiver, donor).
#   bash scripts/probe.sh <sampling gpu> <scoring gpu> <UnifiedReward gpu> [out dir]
# PROBE_TEACHERS holds compose_sample.py's --teacher name=lora arguments (empty: the Flow-GRPO experts of setting 1), e.g.
# for setting 2 (the released DiffusionOPD teachers, all queried at CFG 4.5):
#   R=$COMPOSEOPD_MODELS/DiffusionOPD
#   PROBE_TEACHERS="--teacher geneval=$R/GenEvalTeacher/lora --teacher ocr=$R/OCRTeacher/lora --teacher pickscore=$R/AesTeacher/lora"
# and for its CFG-1 variant (the GenEval teacher, trained without CFG, at its own scale) append
#   "--teacher_cfg geneval=1.0 --donor_delta perp".
# A published student enters as one more --teacher (e.g. selfopd=$COMPOSEOPD_MODELS/Self-OPD), listed in PROBE_DONORS
# (default: geneval ocr pickscore). The joint check samples a whole selected row with the mode mix:<k1>:<g1>:<k2>:<g2>.
set -uo pipefail
GPU=$1; SCORE_GPU=$2; UR_GPU=$3; OUT=${4:-runs/sd3/probe}
cd "$(dirname "${BASH_SOURCE[0]}")/.." && source scripts/env.sh
read -ra TEACHERS <<< "${PROBE_TEACHERS:-}"
MODES="route"
for k in ${PROBE_DONORS:-geneval ocr pickscore}; do for g in 0.25 0.5 1; do MODES="$MODES probe:$k:$g"; done; done
for s in geneval_train128 ocr_train128 pickscore_train128; do
  bash scripts/run_gpu.sh "$GPU" "probe_$s" scripts/sd3/compose_sample.py "${TEACHERS[@]}" --modes $MODES \
      --sets $s --n 128 --bs 16 --out "$OUT"
done
CUDA_VISIBLE_DEVICES=$SCORE_GPU .venv-eval/bin/python scripts/sd3/score_images.py --root "$OUT" \
    --metrics pickscore imagereward ocr geneval hpsv2 --ocr_workers 16 --out_name scores_std &
bash scripts/score_ur.sh "$UR_GPU" "$OUT" &
wait
.venv/bin/python scripts/sd3/select_gamma.py --root "$OUT" --alpha 0.10 --out "$OUT/gamma_selection.md"
