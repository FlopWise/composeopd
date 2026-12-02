import numpy as np

from composeopd.toy.gauss_compose import (
    Gauss,
    Mixture,
    additive,
    compose,
    composed_velocity,
    diag_gauss,
    excess_precision,
    excess_precision_theory,
    mix,
    mixture_tilt,
    sample_moments,
    sample_particles,
    sd3_sigmas,
    tilt,
)


def _rand_gauss(rng, d, scale=1.0):
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    cov = q @ np.diag(rng.uniform(0.2, 2.0, d) * scale) @ q.T
    return Gauss(rng.normal(size=d) * 0.5, cov)


def test_exact_field_reaches_target():
    rng = np.random.default_rng(0)
    g = _rand_gauss(rng, 4)
    m, cov = sample_moments(mix([(1.0, g)]), 4, n_ode=1000)
    assert np.allclose(m, g.mu, atol=1e-6) and np.allclose(cov, g.cov, atol=1e-6)


def test_euler_converges_to_ode():
    rng = np.random.default_rng(1)
    g = _rand_gauss(rng, 3)
    f = mix([(1.0, g)])
    m, cov = sample_moments(f, 3, sigmas=sd3_sigmas(4000))
    assert np.allclose(m, g.mu, atol=2e-3) and np.allclose(cov, g.cov, atol=2e-3)


def test_linear_tilts_compose_exactly():
    rng = np.random.default_rng(2)
    base = _rand_gauss(rng, 4)
    own = Gauss(base.mu + rng.normal(size=4), base.cov)  # same covariance: pure mean shifts
    donor = Gauss(base.mu + rng.normal(size=4), base.cov)
    target = compose(base, [own, donor], [1.0, 0.7])
    m, cov = sample_moments(additive(base, own, [donor], [0.7]), 4, n_ode=1000)
    assert np.allclose(m, target.mu, atol=1e-6) and np.allclose(cov, target.cov, atol=1e-6)


def test_gamma_zero_is_route():
    rng = np.random.default_rng(3)
    base, own, donor = (_rand_gauss(rng, 3) for _ in range(3))
    m, cov = sample_moments(additive(base, own, [donor], [0.0]), 3, n_ode=500)
    assert np.allclose(m, own.mu, atol=1e-6) and np.allclose(cov, own.cov, atol=1e-6)


def test_second_order_excess_precision():
    var = np.array([4.0, 1.0, 0.25])
    ko, kd, g = 0.04, 0.03, 0.8
    base = diag_gauss(0.0, var)
    own, donor = diag_gauss(0.0, var / (1 + ko)), diag_gauss(0.0, var / (1 + kd))
    target = compose(base, [own, donor], [1.0, g])
    for t in (0.2, 0.5, 0.8):
        num = excess_precision(base, [(1.0, own), (g, donor), (-g, base)], target, t)
        th = excess_precision_theory(var, [ko, kd], [1.0, g], t)
        assert np.allclose(num, th, rtol=0.1, atol=1e-6)


def test_mixture_tilt_and_flow():
    rng = np.random.default_rng(4)
    base = _rand_gauss(rng, 2)
    own = _rand_gauss(rng, 2, scale=0.5)
    single = mixture_tilt(Mixture(np.ones(1), (base,)), [tilt(base, own)], [1.0])
    assert np.allclose(single.comps[0].mu, own.mu) and np.allclose(single.comps[0].cov, own.cov)

    mixt = Mixture(np.array([0.3, 0.7]), (Gauss(np.array([-2.0, 0.0]), 0.3 * np.eye(2)), Gauss(np.array([2.0, 1.0]), 0.5 * np.eye(2))))
    x = sample_particles(mixt.velocity, rng.normal(size=(4000, 2)), n_steps=200)
    ref = mixt.sample(200000, rng)
    assert np.allclose(x.mean(0), ref.mean(0), atol=0.1) and np.allclose(np.cov(x.T), np.cov(ref.T), atol=0.15)
    assert abs((x[:, 0] > 0).mean() - 0.7) < 0.03


def test_composed_velocity_beta0_matches_additive_field():
    rng = np.random.default_rng(5)
    base, own, donor = (_rand_gauss(rng, 3) for _ in range(3))
    vel = lambda g: (lambda x, t: x @ g.field(t)[0].T + g.field(t)[1])
    x = rng.normal(size=(5, 3))
    f = additive(base, own, [donor], [0.6])
    m, c = f(0.4)
    ref = x @ m.T + c
    out = composed_velocity(vel(base), vel(own), [vel(donor)], [0.6])(x, 0.4)
    assert np.allclose(out, ref)
    # beta = 1 removes the whole agreeing component of the donor delta along the own delta
    vb, do, dd = vel(base)(x, 0.4), vel(own)(x, 0.4) - vel(base)(x, 0.4), vel(donor)(x, 0.4) - vel(base)(x, 0.4)
    out1 = composed_velocity(vel(base), vel(own), [vel(donor)], [1.0], beta=1.0)(x, 0.4) - vb - do
    agree = (dd * do).sum(1) > 0
    assert np.allclose((out1 * do).sum(1)[agree], 0.0, atol=1e-9)
    assert np.allclose(out1[~agree], dd[~agree])
