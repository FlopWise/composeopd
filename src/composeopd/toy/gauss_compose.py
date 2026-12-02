"""Composed OPD targets for Gaussian experts, in closed form (numpy, CPU only).

An RL expert is modelled as a reward tilt of the base: p_k ∝ p_b exp(r_k), r_k(x) = eta_k·x − ½ x·A_k x. With a
Gaussian base every expert is Gaussian, and the multi-reward optimum p* ∝ p_b exp(Σ_k γ_k r_k) that a composed target
stands for has precision Λ_b + Σ_k γ_k A_k and natural mean Λ_b mu_b + Σ_k γ_k eta_k. Every velocity field here is
affine in x, so carrying N(0, I) from t = 1 to t = 0 with any combination of fields gives a Gaussian whose mean and
covariance are propagated exactly (RK4 for the ODE limit, or the SD3 Euler sampler).

Convention as in gmm.py: x_t = (1 − t) x0 + t eps, v = eps − x0; sampling integrates dx/dt = v from t = 1 to t = 0.
For x0 ~ N(mu, Σ), with a = 1 − t, b = t and S = a²Σ + b²I:
    E[v | x_t = x] = M (x − a mu) − mu,   M = (bI − aΣ) S⁻¹ = (−I + b S⁻¹) / a,
so a combination Σ_k w_k v_k with Σ_k w_k = 1 has time-t precision Σ_k w_k S_k⁻¹. The additive target
v_own + γ (v_donor − v_base) thus differs from the field of p* only through that precision; to second order in the
tilts, its excess relative precision along a direction with base variance v is
    ρ (1 − ρ) [(Σ_k γ_k κ_k)² − Σ_k γ_k κ_k²],   ρ = b² / (a² v + b²),
with κ_k the relative precision gain of expert k along that direction (γ_own = 1). It vanishes at t = 0 and t = 1 and
peaks where the noise matches the direction's scale (b / a = √v): coarse, high-variance directions at high noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

Field = Callable[[float], tuple[np.ndarray, np.ndarray]]  # t -> (M, c) with E[v | x_t = x] = M x + c


@dataclass(frozen=True)
class Gauss:
    mu: np.ndarray  # (d,)
    cov: np.ndarray  # (d, d)

    @property
    def dim(self) -> int:
        return len(self.mu)

    @property
    def prec(self) -> np.ndarray:
        return np.linalg.inv(self.cov)

    def noised_cov(self, t: float) -> np.ndarray:
        a, b = 1.0 - t, t
        return a * a * self.cov + b * b * np.eye(self.dim)

    def field(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        a, b = 1.0 - t, t
        m = np.linalg.solve(self.noised_cov(t), b * np.eye(self.dim) - a * self.cov)  # S and Σ commute
        return m, -a * m @ self.mu - self.mu


def diag_gauss(mu, var) -> Gauss:
    var = np.asarray(var, float)
    return Gauss(np.broadcast_to(np.asarray(mu, float), var.shape).copy(), np.diag(var))


def tilt(base: Gauss, expert: Gauss) -> tuple[np.ndarray, np.ndarray]:
    """(eta, A) of r(x) = eta·x − ½ x·A x with expert ∝ base · exp(r)."""
    return expert.prec @ expert.mu - base.prec @ base.mu, expert.prec - base.prec


def compose(base: Gauss, experts: Sequence[Gauss], gammas: Sequence[float]) -> Gauss:
    """p* ∝ p_b exp(Σ γ_k r_k)."""
    lam, h = base.prec.copy(), base.prec @ base.mu
    for e, g in zip(experts, gammas):
        eta, a = tilt(base, e)
        lam, h = lam + g * a, h + g * eta
    if np.linalg.eigvalsh(lam).min() <= 0:
        raise ValueError("composed precision is not positive definite")
    cov = np.linalg.inv(lam)
    return Gauss(cov @ h, cov)


def mix(terms: Sequence[tuple[float | Callable[[float], float], Gauss]]) -> Field:
    """Σ_k w_k(t) v_k(x, t); weights may be constants or functions of t."""

    def field(t: float):
        m = c = 0.0
        for w, g in terms:
            wt = w(t) if callable(w) else w
            if wt != 0.0:
                mk, ck = g.field(t)
                m, c = m + wt * mk, c + wt * ck
        return m, c

    return field


def additive(base: Gauss, own: Gauss, donors: Sequence[Gauss], gammas: Sequence[float], gate=None) -> Field:
    """v_own + Σ_d γ_d gate(t) (v_d − v_base); gate=None means 1 (constant γ)."""
    terms: list = [(1.0, own)]
    for d, g in zip(donors, gammas):
        w = (lambda t, g=g: g * gate(t)) if gate is not None else g
        neg = (lambda t, g=g: -g * gate(t)) if gate is not None else -g
        terms += [(w, d), (neg, base)]
    return mix(terms)


def sigma_gate(sigma_max: float) -> Callable[[float], float]:
    """Donors only at low noise (train_opd.py donor_sigma_max; SD3 sigma = t)."""
    return lambda t: 1.0 if t <= sigma_max else 0.0


def sd3_sigmas(n: int, shift: float = 3.0) -> np.ndarray:
    """diffusers' SD3 sampling grid: linspace(1, 1/n, n), shifted, then 0."""
    s = np.linspace(1.0, 1.0 / n, n)
    return np.append(shift * s / (1.0 + (shift - 1.0) * s), 0.0)


def sample_moments(field: Field, dim: int, sigmas: np.ndarray | None = None, n_ode: int = 2000):
    """Mean and covariance of x0 when x1 ~ N(0, I) follows dx/dt = field. sigmas: Euler grid; None = RK4 ODE limit."""
    m, cov = np.zeros(dim), np.eye(dim)
    if sigmas is not None:
        for t0, t1 in zip(sigmas[:-1], sigmas[1:]):
            mm, c = field(t0)
            step = np.eye(dim) + (t1 - t0) * mm
            m, cov = m + (t1 - t0) * (mm @ m + c), step @ cov @ step.T
        return m, cov

    def f(t, m, cov):
        mm, c = field(t)
        return mm @ m + c, mm @ cov + cov @ mm.T

    ts = np.linspace(1.0, 0.0, n_ode + 1)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        h = t1 - t0
        k1 = f(t0, m, cov)
        k2 = f(t0 + h / 2, m + h / 2 * k1[0], cov + h / 2 * k1[1])
        k3 = f(t0 + h / 2, m + h / 2 * k2[0], cov + h / 2 * k2[1])
        k4 = f(t1, m + h * k3[0], cov + h * k3[1])
        m = m + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        cov = cov + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return m, cov


def expected_reward(m: np.ndarray, cov: np.ndarray, base: Gauss, expert: Gauss) -> float:
    """E[r(x)] under N(m, cov) for expert's tilt r of base (up to a constant)."""
    eta, a = tilt(base, expert)
    return float(eta @ m - 0.5 * (np.trace(a @ cov) + m @ a @ m))


def kl(m: np.ndarray, cov: np.ndarray, target: Gauss) -> float:
    """KL(N(m, cov) || target)."""
    p = target.prec
    d = m - target.mu
    return float(0.5 * (np.trace(p @ cov) + d @ p @ d - len(m) - np.linalg.slogdet(p @ cov)[1]))


@dataclass(frozen=True)
class Mixture:
    """Σ_j w_j N(mu_j, cov_j); quadratic tilts keep it a mixture, and its velocity is the posterior-weighted
    average of the component velocities (nonlinear in x, so it is sampled with particles)."""

    weights: np.ndarray  # (J,)
    comps: tuple[Gauss, ...]

    def tilted(self, eta: np.ndarray, a: np.ndarray) -> "Mixture":
        """∝ self · exp(eta·x − ½ x·A x)."""
        logw, comps = [], []
        for w, g in zip(self.weights, self.comps):
            lam = g.prec + a
            cov = np.linalg.inv(lam)
            h0, h = g.prec @ g.mu, g.prec @ g.mu + eta
            mu = cov @ h
            # log ∫ N(x; mu_j, cov_j) exp(eta·x − ½ x·A x) dx
            logz = 0.5 * (h @ mu - h0 @ g.mu) + 0.5 * (np.linalg.slogdet(cov)[1] - np.linalg.slogdet(g.cov)[1])
            logw.append(np.log(w) + logz)
            comps.append(Gauss(mu, cov))
        logw = np.array(logw)
        w = np.exp(logw - logw.max())
        return Mixture(w / w.sum(), tuple(comps))

    def velocity(self, x: np.ndarray, t: float) -> np.ndarray:
        """E[v | x_t = x] for particles x: (n, d)."""
        a = 1.0 - t
        logp, vel = [], []
        for w, g in zip(self.weights, self.comps):
            s = g.noised_cov(t)
            diff = x - a * g.mu
            sol = np.linalg.solve(s, diff.T).T
            logp.append(np.log(w) - 0.5 * np.einsum("nd,nd->n", diff, sol) - 0.5 * np.linalg.slogdet(s)[1])
            m, c = g.field(t)
            vel.append(x @ m.T + c)
        logp = np.stack(logp, 1)
        r = np.exp(logp - logp.max(1, keepdims=True))
        r /= r.sum(1, keepdims=True)
        return np.einsum("nj,jnd->nd", r, np.stack(vel))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        j = rng.choice(len(self.weights), size=n, p=self.weights)
        out = np.empty((n, self.comps[0].dim))
        for k, g in enumerate(self.comps):
            idx = np.flatnonzero(j == k)
            out[idx] = rng.multivariate_normal(g.mu, g.cov, size=len(idx))
        return out


def mixture_tilt(base: Mixture, expert_eta_a: Sequence[tuple[np.ndarray, np.ndarray]], gammas: Sequence[float]) -> Mixture:
    """p* ∝ p_b exp(Σ γ_k r_k) for tilts given as (eta, A)."""
    eta = sum(g * e for g, (e, _) in zip(gammas, expert_eta_a))
    a = sum(g * aa for g, (_, aa) in zip(gammas, expert_eta_a))
    return base.tilted(eta, a)


Velocity = Callable[[np.ndarray, float], np.ndarray]  # (particles (n, d), t) -> (n, d)


def composed_velocity(v_base: Velocity, v_own: Velocity, v_donors: Sequence[Velocity], gammas: Sequence[float],
                      beta: float = 0.0, gate: Callable[[float], float] | None = None) -> Velocity:
    """v_own + Σ_d γ_d gate(t) (Δ_d − β [Δ_d·Δ_own / |Δ_own|²]_+ Δ_own), Δ = v − v_base, per particle.
    beta = 0 is the additive target; beta > 0 removes part of each donor delta along the own delta
    (overlap-aware: only agreeing components, which the excess-precision term says are double-counted)."""

    def v(x, t):
        vb = v_base(x, t)
        do = v_own(x, t) - vb
        out = vb + do
        w = 1.0 if gate is None else gate(t)
        for vd, g in zip(v_donors, gammas):
            dd = vd(x, t) - vb
            if beta:
                coef = np.clip((dd * do).sum(-1, keepdims=True) / ((do * do).sum(-1, keepdims=True) + 1e-12), 0.0, None)
                dd = dd - beta * coef * do
            out = out + g * w * dd
        return out

    return v


def sample_particles(velocity: Velocity, x1: np.ndarray, n_steps: int = 400) -> np.ndarray:
    """Carry particles x1 (at t = 1) to t = 0 with RK4 on dx/dt = velocity(x, t)."""
    x = x1.copy()
    ts = np.linspace(1.0, 0.0, n_steps + 1)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        h = t1 - t0
        k1 = velocity(x, t0)
        k2 = velocity(x + h / 2 * k1, t0 + h / 2)
        k3 = velocity(x + h / 2 * k2, t0 + h / 2)
        k4 = velocity(x + h * k3, t1)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def excess_precision(base: Gauss, composed: Sequence[tuple[float, Gauss]], target: Gauss, t: float) -> np.ndarray:
    """Relative excess of Σ_k w_k S_k(t)⁻¹ (weights including the base, summing to 1) over p*'s S(t)⁻¹,
    per coordinate (diagonal experts only)."""
    p = sum(w * np.diag(np.linalg.inv(g.noised_cov(t))) for w, g in composed)
    pt = np.diag(np.linalg.inv(target.noised_cov(t)))
    return p / pt - 1.0


def excess_precision_theory(var, kappas, gammas, t: float) -> np.ndarray:
    """Second-order prediction ρ(1 − ρ)[(Σ γκ)² − Σ γκ²] for base variance var (all gammas, own = 1)."""
    var = np.asarray(var, float)
    a, b = 1.0 - t, t
    rho = b * b / (a * a * var + b * b)
    gk = sum(g * np.asarray(k, float) for g, k in zip(gammas, kappas))
    gk2 = sum(g * np.asarray(k, float) ** 2 for g, k in zip(gammas, kappas))
    return rho * (1.0 - rho) * (gk**2 - gk2)
