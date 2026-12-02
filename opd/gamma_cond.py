"""Gamma-conditioned student: one student for the whole composition frontier.

The target for a rollout at weight g is v_base + Δ_in + g Σ_d w_d Δ_d (w_d from the gate matrix; g = 0 is hard
routing, g = 1 the full gate), and the student is told g through a small embedder added to SD3's time-text embedding,
like FLUX's guidance embedding: g -> sinusoidal features -> MLP -> + temb. The last layer starts at zero, so a fresh
student is exactly the plain LoRA student. The embedder only acts on student calls (GammaHook.gamma set); teacher and
base calls on the shared backbone leave it unset."""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn


class GammaEmbedder(nn.Module):
    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        from diffusers.models.embeddings import TimestepEmbedding, Timesteps

        self.freq = Timesteps(freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.mlp = TimestepEmbedding(freq_dim, dim)
        nn.init.zeros_(self.mlp.linear_2.weight)
        nn.init.zeros_(self.mlp.linear_2.bias)

    def forward(self, gamma: torch.Tensor) -> torch.Tensor:  # (B,) in [0, 1] -> (B, dim)
        w = self.mlp.linear_1.weight
        return self.mlp(self.freq(gamma.float() * 1000.0).to(device=w.device, dtype=w.dtype))


class GammaHook:
    """Forward hook for transformer.time_text_embed: adds embedder(gamma) while `gamma` is set. A batch k times as long
    as gamma (CFG stacks [uncond, cond]) gets gamma repeated k times."""

    def __init__(self, embedder: GammaEmbedder):
        self.embedder = embedder
        self.gamma = None

    def __call__(self, module, args, output):
        if self.gamma is None:
            return output
        g = self.gamma.to(output.device)
        if output.shape[0] != g.shape[0]:
            g = g.repeat(output.shape[0] // g.shape[0])
        return output + self.embedder(g).to(output.dtype)

    @contextmanager
    def use(self, gamma):
        self.gamma = gamma
        try:
            yield
        finally:
            self.gamma = None


def attach(transformer_core: nn.Module, embedder: GammaEmbedder) -> GammaHook:
    """Registers the hook on an SD3Transformer2DModel (not the PEFT wrapper)."""
    hook = GammaHook(embedder)
    transformer_core.time_text_embed.register_forward_hook(hook)
    return hook


def embed_dim(transformer_core: nn.Module) -> int:
    c = transformer_core.config
    return c.num_attention_heads * c.attention_head_dim
