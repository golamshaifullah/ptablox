import os
import numpy as np
import pytest

PAR = "/mnt/data/j0030/J0030+0451/J0030+0451.par"
TIM = "/mnt/data/j0030/J0030+0451/J0030+0451_all.tim"

pytestmark = pytest.mark.skipif(not os.path.exists(PAR), reason="J0030 sandbox data not present")


def test_j0030_backend_smoke():
    from ptablox.backends.libstempo_backend import LibstempoBackend
    b = LibstempoBackend(PAR, TIM, maxobs=5000)
    assert b.name == "J0030+0451"
    assert b.base_residuals().size == 3347
    names = [p for p in ["F0", "F1", "DM"] if p in b.available_fit_parameters()]
    J = b.finite_difference_jacobian(names, eps=1e-3)
    assert J.shape == (3347, len(names))
    assert np.all(np.isfinite(J))
