import numpy as np
from ptablox.likelihood.latent_gp import gaussian_conditional_coefficients, elliptical_slice


def test_gaussian_conditional_shapes():
    rng = np.random.default_rng(2)
    r = rng.normal(size=8)
    F = rng.normal(size=(8, 3))
    Ninv = np.ones(8)
    Phi = np.ones(3)
    draw, mean, precision = gaussian_conditional_coefficients(r, F, Ninv, Phi, rng)
    assert draw.shape == (3,)
    assert mean.shape == (3,)
    assert precision.shape == (3, 3)


def test_elliptical_slice_runs():
    rng = np.random.default_rng(3)
    current = np.zeros(2)
    prior_chol = np.eye(2)
    def ll(x): return -0.5 * np.dot(x, x)
    y, yll = elliptical_slice(current, prior_chol, ll, rng)
    assert y.shape == (2,)
    assert np.isfinite(yll)
