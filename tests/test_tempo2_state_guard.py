from collections import OrderedDict

import numpy as np
import pytest

from ptablox.enterprise.vector import RollbackSafeEnterpriseVectorLogPosterior
from ptablox.parameters import ParameterSpec, ParameterVector


class P:
    def __init__(self, val):
        self.val = val


class FakeT2:
    def __init__(self):
        self.values = {"F0": 10.0, "F1": -2.0}
    def __getitem__(self, name):
        return P(self.values[name])
    def vals(self, values):
        self.values.update({str(k): float(v) for k, v in values.items()})


class FailingPTA:
    def __init__(self, t2):
        self.t2 = t2
    def get_lnprior(self, params):
        return 0.0
    def get_lnlikelihood(self, params):
        self.t2.values["F0"] = 999.0
        raise RuntimeError("interrupted exact timing call")


def test_exception_restores_reference_tempo2_state():
    t2 = FakeT2()
    pv = ParameterVector([ParameterSpec("x", -5, 5, 0)])
    target = RollbackSafeEnterpriseVectorLogPosterior(
        FailingPTA(t2),
        pv,
        t2pulsar=t2,
        timing_reference={"F0": (10.0, 1.0), "F1": (-2.0, 1.0)},
        timing_names=["F0", "F1"],
        verify_interval=1,
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        target.loglike(np.array([0.0]))
    assert t2.values == {"F0": 10.0, "F1": -2.0}
    assert target.n_exception_restores == 1
