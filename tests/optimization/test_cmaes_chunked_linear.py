"""Chunked laminar CMA-ES (``data_chunk_size``) fits under every loss, ``linear`` included.

At c99a24b the search model ignored the row indices nlsq hands it and returned the whole
prediction vector for each ``data_chunk_size`` block, so a chunked ``linear`` search failed on
the first block (``(1800,)`` predictions against ``(1024,)`` targets) and the route returned a
failed fit with infinite chi-squared. The model now returns only the block's rows, so a chunked
search is the same fit as the unchunked one.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import (
    CONTRAST,
    OFFSET,
    _config,
    _synthetic_data,
)
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq.core import fit_nlsq_cmaes

pytestmark = [pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian:UserWarning")]

# 3 angles x 25 times: 1800 off-diagonal rows, so a 1024-row chunk streams two blocks.
_CHUNK = 1024


def _fit(loss: str, mode: str, chunk: int | None):
    cmaes = {
        "enable": True,
        "auto_select": False,
        "nlsq_warmstart": False,
        "warmstart_auto_skip": False,
        "refine_with_nlsq": True,
        "max_generations": 5,
        "popsize": 8,
        "seed": 3,
        "data_chunk_size": chunk,
    }
    extra = {
        "optimization": {
            "nlsq": {"loss": loss, "cmaes": cmaes, "anti_degeneracy": {"per_angle_mode": mode}}
        }
    }
    data = _synthetic_data("laminar_flow", n_t=25, n_phi=3)
    return fit_nlsq_cmaes(
        data, ConfigManager(config_override=_config("laminar_flow", extra_top=extra))
    )


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
@pytest.mark.parametrize("mode", ["averaged", "individual"])
def test_a_chunked_search_is_the_unchunked_fit_and_recovers_the_data(loss: str, mode: str) -> None:
    whole = _fit(loss, mode, None)
    chunked = _fit(loss, mode, _CHUNK)

    assert np.isfinite(chunked.chi_squared)
    np.testing.assert_allclose(chunked.parameters, whole.parameters, rtol=1e-6)
    assert chunked.chi_squared == pytest.approx(whole.chi_squared, rel=1e-6)
    # The fitted vector starts with the per-angle contrast and offset of the data (5 generations
    # and a polish on noisy laminar data: a few percent).
    head = np.asarray(chunked.parameters)[:6]
    np.testing.assert_allclose(head, [CONTRAST] * 3 + [OFFSET] * 3, rtol=5e-2)
