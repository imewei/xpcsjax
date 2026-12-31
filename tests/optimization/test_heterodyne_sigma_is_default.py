"""``two_component`` results say whether per-point uncertainty was supplied (#163)."""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_cfgmgr_and_data
from xpcsjax.optimization.nlsq import fit_nlsq
from xpcsjax.service.fit_quality import sigma_source


@pytest.mark.parametrize(
    ("supplied", "expected"),
    [
        ({}, True),
        ({"sigma": np.full((3, 12, 12), 0.01)}, False),
        # The key this mode weights by: 1 / sigma**2.
        ({"weights": np.full((3, 12, 12), 4.0)}, False),
        ({"weights": None}, True),
    ],
    ids=["none", "sigma", "weights", "null-weights"],
)
def test_sigma_is_default(supplied, expected):
    cfg, data = make_cfgmgr_and_data(n_phi=3, n_t=12)
    result = fit_nlsq({**data, **supplied}, cfg)
    assert result.sigma_is_default is expected
    assert sigma_source(result, "two_component") == "far_lag_estimate"
