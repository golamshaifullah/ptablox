"""Tiny scipy-backed fallback for tests when scikit-sparse is unavailable.
Not a production replacement for CHOLMOD."""
import numpy as np
import scipy.linalg as sl
class CholmodError(Exception):
    pass
class _Factor:
    def __init__(self, A):
        A = A.toarray() if hasattr(A, "toarray") else np.asarray(A)
        try:
            self._cf = sl.cho_factor(A, lower=True, check_finite=False)
        except Exception as exc:
            raise CholmodError(str(exc)) from exc
    def __call__(self, b):
        return sl.cho_solve(self._cf, b, check_finite=False)
    def solve_A(self, b):
        return self(b)
    def logdet(self):
        c, lower = self._cf
        return 2.0 * np.log(np.diag(c)).sum()
def cholesky(A, **kwargs):
    return _Factor(A)
