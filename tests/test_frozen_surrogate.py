import numpy as np

from ptablox.likelihood.frozen_timing import FrozenBlockQuadraticLogLike


def test_full_block_quadratic_is_exact_for_quadratic_target():
    A = np.array([[3.0, 0.7, 0.0], [0.7, 2.0, 0.0], [0.0, 0.0, 5.0]])
    b = np.array([0.3, -0.2, 0.7])

    def loglike(x):
        return float(b @ x - 0.5 * x @ A @ x + 12.0)

    x0 = np.array([0.2, -0.4, 0.1])
    surrogate = FrozenBlockQuadraticLogLike.from_exact(
        loglike,
        x0,
        timing_idx=[0, 1, 2],
        timing_names=["F0", "F1", "DM"],
        blocks={"spin": [0, 1], "dispersion": [2]},
        step=0.03,
        hessian="full",
    )
    rng = np.random.default_rng(123)
    for _ in range(50):
        x = rng.normal(size=3)
        assert abs(surrogate(x) - loglike(x)) < 1e-10
    assert surrogate.n_exact_calibration_calls == 11
