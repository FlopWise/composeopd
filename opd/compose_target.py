"""Overlap-aware composition of expert deltas for the OPD target (inference version in
scripts/sd3/compose_sample.py:project_out). Deltas are (..., C, H, W) transition-mean or velocity differences to the
base model; every leading index (sample, step) is handled on its own. Under any solver whose step mean is affine in
the velocity with shared coefficients, mean deltas are a per-(sample, step) multiple of velocity deltas, so the
projection coefficient is the same in either space."""

from __future__ import annotations

import torch


def project_out_agreeing(dd: torch.Tensor, do: torch.Tensor, beta: float, patch: int = 0, sign: str = "agree") -> torch.Tensor:
    """dd − beta [<dd, do> / |do|²]_+ do: removes beta x the part of the donor delta dd that points along the own
    delta do (only where they agree), over the whole latent (patch=0) or per patch x patch token. float32.
    sign="conflict" uses [.]_− instead: removes the part of dd that points against do."""
    assert sign in ("agree", "conflict"), sign
    part = (lambda c: c.clamp_min(0)) if sign == "agree" else (lambda c: c.clamp_max(0))  # noqa: E731
    shape = dd.shape
    dd, do = dd.float().reshape(-1, *shape[-3:]), do.float().reshape(-1, *shape[-3:])
    if patch:
        b, c, h, w = dd.shape
        tok = lambda z: z.reshape(b, c, h // patch, patch, w // patch, patch)  # noqa: E731
        num, den = (tok(dd) * tok(do)).sum((1, 3, 5), keepdim=True), tok(do).pow(2).sum((1, 3, 5), keepdim=True)
        out = dd - beta * (part(num / den.clamp_min(1e-12)) * tok(do)).reshape(b, c, h, w)
    else:
        num, den = (dd * do).flatten(1).sum(1), do.pow(2).flatten(1).sum(1)
        out = dd - beta * part(num / den.clamp_min(1e-12)).view(-1, 1, 1, 1) * do
    return out.reshape(shape)


def own_weight_of(own_weight, receiver: str) -> float:
    """Weight of the own expert's delta: one number, or {receiver: weight} with 1 for the others (the diagonal)."""
    return float(own_weight.get(receiver, 1.0)) if isinstance(own_weight, dict) else float(own_weight)


def cfg_matched(d: torch.Tensor, gap: torch.Tensor, mode: str) -> torch.Tensor:
    """Donor delta of an expert queried at its own CFG c_k. d = mu_k(c_k) − mu_base(c) is the cross-CFG
    delta against the base at the student's CFG c, gap = mu_base(c) − mu_base(c_k). mode: "cross" keeps d (the expert
    read as "guided base + reward tilt"); "same" gives mu_k(c_k) − mu_base(c_k) = d + gap (read as "base at its own CFG
    + tilt"); "perp" removes the component of d along gap per (sample, step), dropping any guidance difference
    whichever reading holds (d and d + gap have the same perpendicular part)."""
    if mode == "cross":
        return d
    if mode == "same":
        return d + gap
    assert mode == "perp", mode
    dims = (-3, -2, -1)
    coef = (d * gap).sum(dims, keepdim=True) / gap.pow(2).sum(dims, keepdim=True).clamp_min(1e-12)
    return d - coef * gap


def overlap_summary(dd: torch.Tensor, do: torch.Tensor) -> tuple[float, float]:
    """(share of (sample, step) with <dd, do> > 0, mean cosine) for (..., C, H, W) deltas."""
    dd, do = dd.float().flatten(-3), do.float().flatten(-3)
    dot = (dd * do).sum(-1)
    cos = dot / (dd.norm(dim=-1) * do.norm(dim=-1)).clamp_min(1e-12)
    return float((dot > 0).float().mean()), float(cos.mean())
