"""Sequential per-angle path keeps angles closer than 1e-6 as separate slots.

The wrapper used to build its unique-angle table from ``np.round(phi, 6)`` while
data_prep, persist and viz use exact ``np.unique``, so ``phi=[0, 1e-7, 45]`` produced
two slots here and three everywhere else.
"""

from __future__ import annotations

import numpy as np

from tests.optimization import test_fixed_parameters_integration as base
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax

_N_PHYSICAL_STATIC = 3
_PHI = np.array([0.0, 1e-7, 45.0])


def test_sequential_route_keeps_sub_1e6_angles_as_separate_slots():
    top = {
        "optimization": {
            "max_iterations": 3,
            "stratification": {"force_sequential_fallback": True},
        }
    }
    config = ConfigManager(config_override=base._config("static_anisotropic", extra_top=top))
    data = base._synthetic_data("static_anisotropic", n_t=10, n_phi=3)
    data["phi"] = _PHI

    result = fit_nlsq_jax(data, config)

    params = np.asarray(result.parameters)
    n_head = params.size - _N_PHYSICAL_STATIC
    assert n_head == 2 * _PHI.size  # contrast + offset for each of the 3 distinct angles
    assert np.all(np.isfinite(params))
