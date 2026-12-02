#!/usr/bin/env bash
# The training env uses peft 0.10 (as DiffusionOPD does), which cannot read adapter configs written by newer PEFT versions.
# Make loadable copies of the released DiffusionOPD teachers and student and of the published students under runs/models.
#   bash scripts/prepare_loras.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." && source scripts/env.sh
M=$COMPOSEOPD_MODELS; C=".venv-opd/bin/python scripts/opd/peft_compat_lora.py"
for t in Student AesTeacher OCRTeacher GenEvalTeacher; do $C "$M/DiffusionOPD/$t/lora" "runs/models/dopd_peft010/$t/lora"; done
[[ -d $M/Self-OPD ]] && $C "$M/Self-OPD" runs/models/selfopd_peft010/lora
[[ -d $M/DreOPD ]] && $C "$M/DreOPD/DreOPD_Student/lora" runs/models/dreopd_peft010/lora
[[ -d $M/Flow-OPD ]] && $C "$M/Flow-OPD" runs/models/flowopd_peft010/lora
echo done
