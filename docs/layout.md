# Repository layout

```
opd/                      OPD training (adapted from DiffusionOPD, Apache-2.0)
  train_opd.py            trainer; the composed per-step target is built in the training step
  compose_target.py       donor-delta operations: guidance-matched deltas, overlap projection
  gamma_cond.py           the gamma-conditioned student (one student, adjustable composition strength)
  config.py               one config per training run (see "Training runs" below)
scripts/
  sd3/compose_sample.py   sample a composed teacher (any row of Γ, any receiver / donor set) or a student
  sd3/select_gamma.py     Algorithm 1: per-(receiver, donor) gamma from the probe's paired bootstrap
  sd3/score_images.py     GenEval, OCR, PickScore, ImageReward, HPSv2.1, UnifiedReward
  sd3/score_deqa.py       DeQA-Score
  sd3/summarize_d2.py     paired differences with bootstrap intervals (composed teachers)
  opd/summarize_students.py   paired differences with bootstrap intervals (students, groups of seeds)
  sd3/seed_bootstrap.py   intervals that also resample training seeds
  sd3/diversity.py        LPIPS and DINOv2 diversity under several noises per prompt
  sd3/vlm_judge.py        pairwise Qwen3-VL judge (both image orders)
  sd3/vlm_read.py         second text reader for OCR prompts; sd3/vlm_spill.py: unrequested text
  sd3/profile_deltas.py   per-step deltas, including the projection of a CFG-free teacher's delta on the guidance gap
  sd3/proj_frontier.py    quality-diversity frontier of overlap projection on real experts
  toy/run_gauss_compose.py    Section 3 toy study (CPU)
  probe.sh, train.sh, eval_student.sh, score_ur.sh       entry points (below)
src/composeopd/toy/       exact Gaussian and particle composition used by the toy study
data/prompts/             test prompts, the held-out training prompts of the probe (128 / 512 per domain), unused prompts
envs/locks/               exact package versions of every environment
tests/                    unit tests (pytest)
```

