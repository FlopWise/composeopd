# Third-party code and models

`opd/train_opd.py` and `opd/dopd_config/` are adapted from DiffusionOPD (Apache-2.0); the header of `train_opd.py`
lists the changes. The training prompts, the `flow_grpo` package and the GenEval scorer are used unchanged from
DiffusionOPD. All models are public checkpoints downloaded by `scripts/download_models.sh` and used under their
licenses.
