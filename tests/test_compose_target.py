import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "opd"))
sys.path.insert(0, str(ROOT / "scripts" / "sd3"))
import compose_sample  # noqa: E402
from compose_sample import project_out  # noqa: E402
from compose_target import overlap_summary, own_weight_of, project_out_agreeing  # noqa: E402


def test_matches_inference_projection_per_sample_and_step():
    g = torch.Generator().manual_seed(0)
    dd, do = torch.randn(3, 4, 16, 8, 8, generator=g), torch.randn(3, 4, 16, 8, 8, generator=g)
    for patch in (0, 2):
        out = project_out_agreeing(dd, do, 0.7, patch)
        ref = torch.stack([project_out(dd[:, j], do[:, j], 0.7, patch) for j in range(4)], dim=1)
        assert out.shape == dd.shape
        assert torch.allclose(out, ref, atol=1e-6)


def test_beta_one_removes_agreeing_component_only():
    do = torch.zeros(2, 1, 1, 2, 2)
    do[..., 0, 0] = 1.0
    dd = torch.zeros(2, 1, 1, 2, 2)
    dd[0, ..., 0, 0], dd[0, ..., 1, 1] = 2.0, 3.0  # agrees with the own delta: its part along it goes
    dd[1, ..., 0, 0], dd[1, ..., 1, 1] = -2.0, 3.0  # conflicts: left as is
    out = project_out_agreeing(dd, do, 1.0)
    assert torch.allclose(out[0, ..., 0, 0], torch.zeros(1)) and torch.allclose(out[0, ..., 1, 1], torch.tensor([3.0]))
    assert torch.allclose(out[1], dd[1])
    assert torch.equal(project_out_agreeing(dd, do, 0.0), dd)


def test_overlap_summary():
    a = torch.ones(2, 3, 1, 2, 2)
    b = a.clone()
    b[1] = -1.0
    pos, cos = overlap_summary(a, b)
    assert abs(pos - 0.5) < 1e-6 and abs(cos) < 1e-6


def test_diag_mode_scales_the_own_delta(monkeypatch):
    v = {"base": torch.full((1, 2), 1.0), "geneval": torch.full((1, 2), 3.0), "ocr": torch.full((1, 2), -1.0)}
    monkeypatch.setattr(compose_sample, "base_velocity", lambda pipe, x, t, e, p, cfg: (v["base"], torch.zeros(1, 2)))
    monkeypatch.setattr(compose_sample, "velocity", lambda pipe, k, x, t, e, p, cfg: v[k])

    def run(mode):
        return compose_sample.composed_velocity(None, mode, "geneval_train128", ["geneval", "ocr"], None, None, None, None, 4.5, 1.0)

    assert torch.equal(run("diag:0"), v["geneval"])  # route
    assert torch.equal(run("diag:0.5"), torch.full((1, 2), 4.0))  # 1 + 1.5 * 2
    assert torch.equal(run("diag:0:ocr:0.25"), run("mix:ocr:0.25"))
    assert torch.equal(run("diag:0.5:ocr:0.25"), torch.full((1, 2), 3.5))  # 1 + 1.5 * 2 + 0.25 * (-2)


def test_own_weight_of():
    assert own_weight_of(0.8, "ocr") == 0.8
    weights = {"geneval": 1.25, "pickscore": 1.1}
    assert own_weight_of(weights, "geneval") == 1.25 and own_weight_of(weights, "ocr") == 1.0
