# Setup

The code runs on Linux with NVIDIA GPUs and uses [uv](https://github.com/astral-sh/uv). The model weights and the third-party
scorers need conflicting package versions, so the code uses six environments, each pinned by a lock file:

| env | purpose | setup |
|---|---|---|
| `.venv` | sampling, the probe, the toy study, tests | `bash scripts/setup_main_env.sh` |
| `.venv-opd` | OPD training (DiffusionOPD's pins: diffusers 0.33.1, peft 0.10) | `bash scripts/setup_opd_env.sh` |
| `.venv-eval` | GenEval, OCR, PickScore, ImageReward, HPSv2.1, LPIPS (torch 2.0, sm_80 to sm_89 GPUs) | `bash scripts/setup_eval_env.sh` |
| `.venv-deqa` | DeQA-Score | `bash scripts/setup_deqa_env.sh` |
| `.venv-sglang04`, `.venv-sglang` | UnifiedReward server; Qwen3-VL judge and reader | `bash scripts/setup_vlm_env.sh` |

`scripts/env.sh` holds the paths: model weights go to `models/` unless `COMPOSEOPD_MODELS` is set. Then:

```bash
bash scripts/download_models.sh setting1     # base, DiffusionOPD teachers, Flow-GRPO experts, scorers, judge
bash scripts/download_models.sh published    # Self-OPD, DreOPD, Flow-OPD (Section 4.4)
bash scripts/prepare_loras.sh                # copies of the released LoRAs that peft 0.10 can load (runs/models/)
.venv/bin/python -m pytest -q tests
```

The training prompts and the GenEval scorer come from DiffusionOPD (`scripts/setup_third_party.sh`, called by the setup
scripts).

