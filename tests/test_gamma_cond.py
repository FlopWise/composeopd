import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "opd"))
from gamma_cond import GammaEmbedder, attach  # noqa: E402


class Core(nn.Module):
    """Stand-in for SD3Transformer2DModel: time_text_embed output feeds the rest."""

    def __init__(self, dim=8):
        super().__init__()
        self.time_text_embed = nn.Linear(3, dim)
        self.head = nn.Linear(dim, 2)

    def forward(self, x):
        return self.head(self.time_text_embed(x))


def test_fresh_embedder_is_identity_and_hook_only_acts_when_set():
    torch.manual_seed(0)
    core, emb = Core(), GammaEmbedder(8, freq_dim=16)
    hook = attach(core, emb)
    x = torch.randn(4, 3)
    y0 = core(x)
    with hook.use(torch.tensor([0.0, 1.0, 0.5, 0.25])):
        assert torch.allclose(core(x), y0)  # zero-initialised last layer
    nn.init.normal_(emb.mlp.linear_2.weight)
    with hook.use(torch.tensor([0.0, 1.0, 0.5, 0.25])):
        y1 = core(x)
    assert not torch.allclose(y1, y0)
    assert torch.allclose(core(x), y0)  # unset again after the context


def test_cfg_batch_repeats_gamma_and_gradients_reach_embedder():
    torch.manual_seed(0)
    core, emb = Core(), GammaEmbedder(8, freq_dim=16)
    nn.init.normal_(emb.mlp.linear_2.weight)
    hook = attach(core, emb)
    x = torch.randn(2, 3)
    g = torch.tensor([0.0, 1.0])
    with hook.use(g):
        y = core(torch.cat([x, x]))  # [uncond, cond] stacked
        ref = core(x)
    assert torch.allclose(y[:2], ref) and torch.allclose(y[2:], ref)
    with hook.use(g):
        core(x).sum().backward()
    assert emb.mlp.linear_1.weight.grad is not None and emb.mlp.linear_1.weight.grad.abs().sum() > 0
