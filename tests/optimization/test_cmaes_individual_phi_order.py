"""CMA-ES ``individual`` scaling slots are in sorted-unique phi order for any row order."""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq.core import fit_nlsq_cmaes

pytestmark = [pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian:UserWarning")]


def test_cmaes_individual_scaling_slots_follow_sorted_phi() -> None:
    data = _synthetic_data("laminar_flow")
    data["g2"] = data["g2"] + np.array([0.0, 0.05, 0.10])[:, None, None]
    rev = {**data, **{k: data[k][::-1].copy() for k in ("phi", "g2", "sigma")}}
    extra = {
        "optimization": {
            "nlsq": {
                "cmaes": {"enable": True, "auto_select": False},
                "anti_degeneracy": {"per_angle_mode": "individual"},
            }
        }
    }

    def fit(d):
        return fit_nlsq_cmaes(
            d, ConfigManager(config_override=_config("laminar_flow", extra_top=extra))
        )

    asc, rv = fit(data), fit(rev)
    n = 3
    off_a, off_r = np.asarray(asc.parameters)[n : 2 * n], np.asarray(rv.parameters)[n : 2 * n]
    # Offsets differ by 0.05 per angle; a slot swap would show up as a ~0.1 error.
    np.testing.assert_allclose(off_r, off_a, atol=0.02)
