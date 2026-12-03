# ComposeOPD

Code for *ComposeOPD: Composing Diffusion Teachers and Published Students, Screened Before Training* (manuscript, 2026).

ComposeOPD distills one student from a **composed target**: the velocity of a receiver model plus weighted velocity
deltas of the other models on the same backbone. The composition weights are screened at inference, before any
training, by sampling the composed target: an on-policy distillation student learns to reproduce its target, so the
samples preview the student.

## At a glance

- One composed target covers routing, task arithmetic, convex mixing and teacher extrapolation, and it admits any model
  on the backbone as a teacher, published students included, without their training data or rewards.
- The screen is inference-only (about one GPU-hour per donor). Its previews rank the trained students with a Spearman
  correlation of 0.85 over 49 comparisons, and of 0.98 on eight compositions that were trained after the rule was fixed
  (`results/preview_summary.json`).
- A student composed from Self-OPD and the DiffusionOPD teachers reaches the highest OCR accuracy of the five models in
  the table below, and a VLM judge prefers it to each of the four published students.

## Results

The table is generated from `results/main_table.json` (test prompts, means). Run `python3 scripts/make_tables.py` after
changing the JSON; `tests/test_results.py` fails if this README is out of date.

<!-- BEGIN GENERATED: results table -->
| Model | GenEval | OCR | OCR (2nd reader) | PickScore | PickScore, OCR prompts | UnifiedReward, OCR prompts | HPSv2.1, DrawBench | LPIPS diversity, GenEval prompts |
|---|---|---|---|---|---|---|---|---|
| DiffusionOPD student | 0.944 | 0.949 | 0.969 | 23.75 | 22.36 | 3.590 | 0.338 | 0.318 |
| Self-OPD | 0.981 | 0.950 | 0.978 | 22.78 | 24.46 | 4.020 | 0.316 | 0.344 |
| DreOPD | 0.957 | 0.944 | 0.966 | 23.75 | 22.21 | 3.580 | 0.349 | 0.286 |
| Flow-OPD | 0.901 | 0.934 | 0.945 | 22.79 | 23.31 | 3.950 | 0.306 | 0.517 |
| ComposeOPD (ours) | 0.973 | 0.962 | 0.981 | 23.79 | 23.97 | 4.030 | 0.338 | 0.348 |

Judge win rate of ComposeOPD against each model (Qwen3-VL-32B, test prompts): DiffusionOPD student 0.698, Self-OPD 0.586, DreOPD 0.639, Flow-OPD 0.751.
<!-- END GENERATED: results table -->

Full definitions of the metrics, the intervals and the protocol are in the paper.

## Quick start

The tests and the toy study run on CPU. The setup script needs [uv](https://github.com/astral-sh/uv) and Python 3.12;
it pins the packages with `envs/locks/main.txt`.

```bash
git clone https://github.com/FlopWise/composeopd && cd composeopd
bash scripts/setup_main_env.sh
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/toy/run_gauss_compose.py --out runs/toy/toy_gauss_compose
```

The toy study reproduces Section 3 of the paper (Figure 3). The GPU pipeline needs the other environments, which are
described in [docs/setup.md](docs/setup.md).

## Reproducing the paper

[docs/reproduce.md](docs/reproduce.md) lists, for each training row of the paper, the named run in `opd/config.py`, and
the commands that sample, score, train and compare. The table of training runs is at the end of that page.

## Documentation

| Page | Content |
|---|---|
| [docs/setup.md](docs/setup.md) | environments, model weights, the test command |
| [docs/reproduce.md](docs/reproduce.md) | composed teachers, the screen (Algorithm 1), training, comparisons |
| [docs/layout.md](docs/layout.md) | where the method, the scripts and the configs live |
| [docs/third_party.md](docs/third_party.md) | code and models used from other projects, with their licenses |

## Project page

`site/` builds a static project page (`bash site/build.sh`, output in `site/dist/`). It is published to GitHub Pages
from this repository.

## Citation

```bibtex
@misc{li2026composeopd,
  title  = {ComposeOPD: Composing Diffusion Teachers and Published Students, Screened Before Training},
  author = {Runguo Li and Yueqianji Chen and Junjie Huang and Dezhen Lu and Hechuan Shen and Xi Xiao and Ruiqi Chen and Qingpo Wuwu},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/FlopWise/composeopd}
}
```

The same information is in [CITATION.cff](CITATION.cff).

## License

The code is released under the Apache License 2.0 ([LICENSE](LICENSE)). Third-party code and models keep
their own licenses ([docs/third_party.md](docs/third_party.md)).
