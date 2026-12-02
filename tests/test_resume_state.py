"""Exact-resume check for opd/resume_state.py (CPU): training 3 steps, saving, restoring into a freshly initialised
model and training 3 more steps must reproduce an uninterrupted 6-step run bit for bit (params, optimizer, EMA, RNG)."""

import os
import random
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "opd"))
from resume_state import load_resume_state, save_resume_state, truncate_train_log  # noqa: E402


class _Acc:  # the parts of accelerate.Accelerator that resume_state uses
    process_index, is_main_process, scaler = 0, True, None

    def wait_for_everyone(self):
        pass


class _EMA:
    def __init__(self, params):
        self.ema_parameters = [p.detach().clone() for p in params]

    def step(self, params):
        for e, p in zip(self.ema_parameters, params):
            e.mul_(0.9).add_(0.1 * p.detach())


def _make(seed):
    torch.manual_seed(seed)
    model = torch.nn.Linear(8, 4)
    params = list(model.parameters())
    return model, params, torch.optim.AdamW(params, lr=1e-2), _EMA(params)


def _train(model, params, opt, ema, mix_rng, steps):
    for _ in range(steps):
        x = torch.randn(16, 8) + random.random() + float(np.random.rand()) + mix_rng.random()  # every RNG matters
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema.step(params)


def _seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def test_exact_resume():
    _seed_all(0)
    model, params, opt, ema = _make(1)
    mix = random.Random(7)
    _train(model, params, opt, ema, mix, 6)
    ref = [p.detach().clone() for p in params], [e.clone() for e in ema.ema_parameters], torch.randn(3)

    with tempfile.TemporaryDirectory() as d:
        _seed_all(0)
        model, params, opt, ema = _make(1)
        mix = random.Random(7)
        _train(model, params, opt, ema, mix, 3)
        save_resume_state(d, _Acc(), params, ema, opt, epoch=3, global_step=3, mix_rng=mix)

        _seed_all(123)  # a different process: other init, other RNG
        model, params, opt, ema = _make(99)
        epoch, step, mix_state = load_resume_state(d, _Acc(), params, ema, opt)
        assert (epoch, step) == (3, 3)
        mix = random.Random()
        mix.setstate(mix_state)
        _train(model, params, opt, ema, mix, 3)
        got = [p.detach().clone() for p in params], [e.clone() for e in ema.ema_parameters], torch.randn(3)

    for a, b in zip(ref[0], got[0]):
        assert torch.equal(a, b), "params differ"
    for a, b in zip(ref[1], got[1]):
        assert torch.equal(a, b), "EMA differs"
    assert torch.equal(ref[2], got[2]), "torch RNG differs"


def test_nothing_to_resume_and_truncate():
    with tempfile.TemporaryDirectory() as d:
        model, params, opt, ema = _make(0)
        assert load_resume_state(d, _Acc(), params, ema, opt) is None
        with open(os.path.join(d, "train_log.jsonl"), "w") as f:
            f.write("".join(f'{{"epoch": {e}, "loss": 0.1}}\n' for e in range(1, 8)))
        truncate_train_log(d, 5)
        assert [l for l in open(os.path.join(d, "train_log.jsonl")).read().splitlines()][-1].startswith('{"epoch": 5')


if __name__ == "__main__":
    test_exact_resume()
    test_nothing_to_resume_and_truncate()
    print("resume_state tests passed")
