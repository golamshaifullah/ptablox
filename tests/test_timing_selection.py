import numpy as np
import pytest

from ptablox.timing_selection import (
    automatic_timing_blocks,
    resolve_timing_blocks,
    resolve_timing_parameters,
)


class Par:
    def __init__(self, err):
        self.err = err


class FakeT2:
    def __init__(self):
        self._all = ["F0", "F1", "RAJ", "DECJ", "DM", "PB", "GLF0_1", "ZERO"]
        self._fit = ["F0", "F1", "RAJ", "DECJ", "DM", "PB", "ZERO"]
        self._errors = {name: 1.0 for name in self._all}
        self._errors["ZERO"] = 0.0

    def pars(self, which=None):
        if which == "fit":
            return self._fit
        if which == "set":
            return self._all
        return self._all

    def __getitem__(self, name):
        return Par(self._errors[name])


def test_all_fit_skips_zero_error():
    selection = resolve_timing_parameters(FakeT2(), "all-fit")
    assert selection.selected == ("F0", "F1", "RAJ", "DECJ", "DM", "PB")
    assert selection.skipped_zero_error == ("ZERO",)


def test_explicit_zero_error_is_rejected():
    with pytest.raises(ValueError, match="zero_error"):
        resolve_timing_parameters(FakeT2(), ["F0", "ZERO"])


def test_physics_blocks_cover_all_indices():
    names = ["F0", "F1", "RAJ", "DM", "PB", "GLF0_1"]
    idx = np.array([3, 5, 7, 11, 13, 17])
    blocks = resolve_timing_blocks(names, idx, "auto")
    assert blocks["spin"].tolist() == [3, 5]
    assert blocks["astrometry"].tolist() == [7]
    assert blocks["dispersion"].tolist() == [11]
    assert blocks["binary"].tolist() == [13]
    assert blocks["glitch"].tolist() == [17]
    assert sum(len(x) for x in blocks.values()) == len(names)
