import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sd3"))
from compose_sample import ties_merge  # noqa: E402


def test_agreeing_deltas_are_averaged_not_summed():
    d = torch.ones(1, 1, 4, 4)
    out = ties_merge([d, d, d], keep=1.0)
    assert torch.allclose(out, d)


def test_disjoint_deltas_keep_full_value():
    a = torch.zeros(1, 1, 2, 2)
    b = torch.zeros(1, 1, 2, 2)
    a[..., 0, 0] = 2.0
    b[..., 1, 1] = -3.0
    out = ties_merge([a, b], keep=1.0)
    assert out[0, 0, 0, 0] == 2.0 and out[0, 0, 1, 1] == -3.0 and out[0, 0, 0, 1] == 0.0


def test_sign_election_drops_minority():
    a = torch.full((1, 1, 1, 2), 1.0)
    b = torch.full((1, 1, 1, 2), 1.0)
    c = torch.full((1, 1, 1, 2), -0.5)
    out = ties_merge([a, b, c], keep=1.0)
    assert torch.allclose(out, torch.ones(1, 1, 1, 2))


def test_project_out_removes_only_agreeing_part():
    from compose_sample import project_out

    g = torch.Generator().manual_seed(0)
    do = torch.randn(3, 16, 8, 8, generator=g)
    dd = torch.randn(3, 16, 8, 8, generator=g)
    dd[0] = 0.5 * do[0] + 0.1 * dd[0]  # agrees with the own delta
    dd[1] = -do[1]  # opposes it: left unchanged
    out = project_out(dd, do, beta=1.0)
    assert torch.allclose((out[0] * do[0]).sum(), torch.tensor(0.0), atol=1e-3)
    assert torch.allclose(out[1], dd[1])
    assert torch.allclose(project_out(dd, do, beta=0.0), dd)
    half = project_out(dd, do, beta=0.5)
    assert torch.allclose(half[0], 0.5 * (dd[0] + out[0]), atol=1e-5)
    # per 2x2 token: every token of an agreeing sample is orthogonalised on its own
    tok = project_out(dd, do, beta=1.0, patch=2)
    t = lambda z: z[0].reshape(16, 4, 2, 4, 2)  # noqa: E731
    dots = (t(tok) * t(do)).sum((0, 2, 4))
    agree = (t(dd) * t(do)).sum((0, 2, 4)) > 0
    assert torch.allclose(dots[agree], torch.zeros_like(dots[agree]), atol=1e-4)


def test_overlap_stats():
    from compose_sample import overlap_stats

    do = torch.randn(2, 16, 8, 8)
    st = overlap_stats(500.0, torch.stack([2 * do[0], -do[1]]), do)
    assert abs(st["cos"][0] - 1) < 1e-5 and abs(st["cos"][1] + 1) < 1e-5
    assert abs(st["coef"][0] - 2) < 1e-4 and st["agree_tok"] == [1.0, 0.0]
