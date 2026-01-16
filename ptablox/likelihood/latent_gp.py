from __future__ import annotations
import numpy as np
import scipy.linalg as sl

Array = np.ndarray

def gaussian_conditional_coefficients(r: Array, F: Array, Ninv_diag: Array, Phi_diag: Array, rng: np.random.Generator):
    """Exact Gibbs draw for latent GP coefficients with diagonal N and Phi."""
    r = np.asarray(r, dtype=float)
    F = np.asarray(F, dtype=float)
    Ninv_diag = np.asarray(Ninv_diag, dtype=float)
    Phi_diag = np.asarray(Phi_diag, dtype=float)
    FN = F * Ninv_diag[:, None]
    precision = F.T @ FN + np.diag(1.0 / Phi_diag)
    cf = sl.cho_factor(precision, lower=True, check_finite=False)
    mean = sl.cho_solve(cf, F.T @ (Ninv_diag * r), check_finite=False)
    z = rng.normal(size=mean.size)
    L = np.tril(cf[0])
    draw = mean + sl.solve_triangular(L.T, z, lower=False, check_finite=False)
    return draw, mean, precision

def elliptical_slice(current: Array, prior_chol: Array, loglike_fn, rng: np.random.Generator, cur_loglike: float | None = None, angle_range: float = 0.0):
    """Elliptical slice sampling for a latent Gaussian-prior block."""
    current = np.asarray(current, dtype=float)
    if cur_loglike is None:
        cur_loglike = float(loglike_fn(current))
    nu = prior_chol @ rng.normal(size=current.size)
    logy = cur_loglike + np.log(rng.uniform())
    if angle_range <= 0.0:
        theta = rng.uniform(0.0, 2.0 * np.pi)
        theta_min, theta_max = theta - 2.0 * np.pi, theta
    else:
        theta_min = rng.uniform(-angle_range, 0.0)
        theta_max = theta_min + angle_range
        theta = rng.uniform(theta_min, theta_max)
    while True:
        proposal = current * np.cos(theta) + nu * np.sin(theta)
        ll = float(loglike_fn(proposal))
        if ll > logy:
            return proposal, ll
        if theta < 0.0:
            theta_min = theta
        else:
            theta_max = theta
        theta = rng.uniform(theta_min, theta_max)
