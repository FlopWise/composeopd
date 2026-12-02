# Reproducing the paper

Each training row of the paper maps to a named run in `opd/config.py` (listed in the table below), and each comparison to the scripts that score it. The headline numbers that the README reports are copied, with their source, into `results/`. Reproduction levels: L0 (read the results, CPU), L1 (install, run the tests, a smoke run), L2 (score the released checkpoints), L3 (train from the named configs; one GPU per student run).

All commands run from this folder. Samples share their initial noise across models (it depends only on the prompt
index), so every comparison is paired by prompt.

**Toy study (Section 3, Figure 3).** CPU only, a few minutes:
```bash
.venv/bin/python scripts/toy/run_gauss_compose.py --out runs/toy/toy_gauss_compose
```

**Composed teachers at inference (Section 4.1, Figure 4).** Composed targets are sampled directly, with no training:
```bash
bash scripts/run_gpu.sh 0 compose scripts/sd3/compose_sample.py --modes route gated:0.25 gated:0.5 additive convex \
    --n 512 --out runs/sd3/compose
.venv-eval/bin/python scripts/sd3/score_images.py --root runs/sd3/compose
.venv/bin/python scripts/sd3/summarize_d2.py --root runs/sd3/compose --ref route
```
`compose_sample.py` documents every mode. Some examples:
- `probe:<donor>:<gamma>` adds one donor;
- `mix:<k1>:<g1>:<k2>:<g2>` samples a whole row of Γ;
- `--teacher name=<lora>` adds any LoRA on the backbone (a published student, for example) as a teacher;
- `--teacher_cfg geneval=1.0 --donor_delta perp` queries a CFG-free teacher at its own scale (Section 2).

**Screening Γ before training (Algorithm 1).** About one GPU-hour per donor and teacher set:
```bash
bash scripts/probe.sh 0 1 2 runs/sd3/probe        # sampling GPU, scoring GPU, UnifiedReward GPU
```
The result is `runs/sd3/probe/gamma_selection.md`. It gives the selected gamma per (receiver, donor) under the harm rule:
own reward, HPSv2.1 and UnifiedReward, paired bootstrap, 90% intervals, contiguity over the grid. For the joint check,
sample each selected row with `mix:` and step down the donor whose single-donor harm is largest until the row passes;
`select_gamma.py --baseline route` compares rows the same way. Set `PROBE_TEACHERS` for the released DiffusionOPD teachers
or for published students as donors; `probe.sh` shows the arguments.

**Training a student.**
```bash
bash scripts/train.sh 0 dopdS_zooB_long_s1_1g      # one GPU; checkpoints in runs/opd/<run>/checkpoints/checkpoint-<epoch>
bash scripts/eval_student.sh 0 opd_dopdS_zooB_s1_1g 300
bash scripts/score_ur.sh 0 runs/sd3/students/opd_dopdS_zooB_s1_1g_ep300
.venv-deqa/bin/python scripts/sd3/score_deqa.py --root runs/sd3/students/opd_dopdS_zooB_s1_1g_ep300
```
One epoch is one optimizer step on 27 prompts (9 per domain). Configs ending in `_1g` run on one GPU, and those ending
in `_3g` on three with the same batch. `_s1` and `_s2` are training seeds 1 and 2; no suffix means seed 42. A run
resumes exactly (optimizer, EMA, RNG) when restarted. A `_long` or `_cont` config continues the run of the same name
without that suffix to more updates.

**Comparisons.** Students and references are compared with paired bootstrap intervals over prompts, after averaging
training seeds per prompt:
```bash
.venv/bin/python scripts/opd/summarize_students.py --compose runs/sd3/compose --students runs/sd3/students --max_idx 512 \
    --groups OURS=opd_dopdS_zooB_s1_1g_ep300,opd_dopdS_zooB_s2_1g_ep300 \
             CTRL=opd_dopdS_zroute2_s1_1g_ep300,opd_dopdS_zroute2_s2_1g_ep300 --pairs OURS:CTRL
```
`--indep`, `--drawbench` and `--deqa` report the other metrics. `seed_bootstrap.py` also resamples training seeds.
`vlm_judge.py --backend hf --model_path models/Qwen3-VL-32B-Instruct --pair A=...:B=...` runs the judge;
`diversity.py` measures diversity; `vlm_read.py` and `vlm_spill.py` run the text reader.

## Training runs

Seeds 42, 1 and 2 (`<name>`, `<name>_s1`, `<name>_s2`) unless noted. Checkpoints are evaluated at the last epoch.

| paper | configs |
|---|---|
| Setting 1, Table 2 (row 1); supplementary Table 1 | routing `route_1g`; probe-selected Γ (α = 0.10) `gated_strict_1g`; on three GPUs: `opd_route`, fixed gate γ = 0.5 `opd_gated`, `opd_convex`, `additive_3g`, α = 0.05 `gated_probe_3g`, α = 0.10 `gated_strict_3g` |
| Setting 1, DeQA as a fourth donor; overlap projection | `gated_strict4_3g`; `gated_strict4_projge_3g` |
| Setting 2, fine-tuned from the released student (Table 2) | `dopdS_route_1g`, `dopdS_probe_1g` (100 epochs); 1000 epochs: `dopdS_route_long_1g`, `dopdS_probe_long_1g` |
| Setting 2, from scratch (Table 2) | `dopdT_route_1g`, `dopdT_probe_1g` (300); `dopdT_route_cont_1g`, `dopdT_probe_cont_1g` (1000) |
| Gamma-conditioned student (Table 2) | `gcond_strict3_1g` |
| Table 1 | setting-1 Γ in setting 2 `dopdT_strict_3g`; CFG-4.5 Γ at CFG 1 `dopdS_probe_gcfg1_3g`; isolated pass `dopdS_probe_ocrpick05_3g`; α = 0.10 / 0.05 `gated_strict_3g` / `gated_probe_3g` |
| GenEval teacher at CFG 1 (Section 4.3) | routing `dopdS_route_gcfg1_1g`; re-selected row `dopdS_probe2_gcfg1_1g`; re-probed OCR row `dopdS_probe3_gcfg1_1g` |
| Donor of the receiver's own reward | `dopdS_fg_1g` |
| Flow-OPD-style anchor, same budget | `dopdS_mar025_1g` (seeds 42, 1) |
| Forward test of the preview (eight rows) | `dopdS_fwd<row>_1g` (seeds 42, 1); rows in `FORWARD_ROWS` |
| Composed published student, ours (Section 4.4, Figures 1 and 6, Tables 3 and 4) | `dopdS_zooB_long_s1_1g`, `dopdS_zooB_long_s2_1g` (300 epochs from Self-OPD; third seed `dopdS_zooB_long_1g`) |
| Same-start controls | no donors `dopdS_zroute2_s{1,2}_1g`; routing `dopdS_zroute_s{1,2}_1g`; same Γ from the released student `dopdS_zooA_long_s{1,2}_1g` |
| Single-state supervision (cost) | `route_single_3g`, `gated_single_3g` |

