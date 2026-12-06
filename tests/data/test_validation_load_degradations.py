"""A16: the loader's load_degradations string list must not make valid data invalid."""

import numpy as np
import pytest

from xpcsjax.data.validation import validate_xpcs_data


def _data():
    n = 4
    return {
        "wavevector_q_list": np.array([0.01]),
        "phi_angles_list": np.array([0.0]),
        "t1": np.arange(n) * 0.1,
        "t2": np.arange(n) * 0.1,
        "c2_exp": np.ones((1, n, n)),
    }


@pytest.mark.parametrize("level", ["basic", "full"])
def test_load_degradations_is_ignored_by_numeric_checks(level):
    clean = validate_xpcs_data(_data(), validation_level=level)
    data = _data()
    data["load_degradations"] = ["phi filter fell back to all angles"]
    report = validate_xpcs_data(data, validation_level=level)
    assert report.is_valid == clean.is_valid
    assert "load_degradations" not in (report.data_statistics or {})


def test_canonical_arrays_are_still_checked():
    data = _data()
    data["load_degradations"] = ["x"]
    data["c2_exp"][0, 1, 2] = np.nan
    assert not validate_xpcs_data(data, validation_level="basic").is_valid
