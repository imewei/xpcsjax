"""The public laminar CMA-ES route evaluates only the rows of each streamed block.

nlsq hands the search model one ``data_chunk_size`` block of row indices at a time; the model
must return one prediction per row of the block, whatever the loss. A model that returned the
whole grid for every block failed on the first chunk (``(1800,)`` predictions against ``(1024,)``
targets), and the route reported a failed fit with infinite chi-squared.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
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
        "refine_with_nlsq": False,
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


@pytest.mark.parametrize(
    ("loss", "mode"),
    [("huber", "averaged"), ("huber", "individual"), ("huber", "constant"), ("linear", "averaged")],
)
def test_chunked_search_matches_the_unchunked_search(loss: str, mode: str) -> None:
    whole = _fit(loss, mode, None)
    chunked = _fit(loss, mode, _CHUNK)
    assert np.isfinite(chunked.chi_squared)
    np.testing.assert_allclose(chunked.parameters, whole.parameters, rtol=1e-8)
    assert chunked.chi_squared == pytest.approx(whole.chi_squared, rel=1e-8)


# --- heterodyne: its three CMA-ES routes gather the residual by row id ------------------------

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component  # noqa: E402
from xpcsjax.optimization.nlsq import heterodyne_core  # noqa: E402
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig  # noqa: E402


def _heterodyne_fit(chunk: int | None, mode: str) -> tuple[Any, list[int | None]]:
    """Fit once with ``data_chunk_size=chunk``; also the chunk size each real search received.

    The patch lives only inside this call, so a second fit never wraps the first one's wrapper.
    """
    from xpcsjax.optimization.nlsq import cmaes_wrapper

    real = heterodyne_core.fit_with_cmaes
    real_fit = cmaes_wrapper.CMAESWrapper.fit
    received: list[int | None] = []

    def with_chunk(**kwargs):
        kwargs["config"].data_chunk_size = chunk
        kwargs["config"].seed = 3
        return real(**kwargs)

    def spy(self, *args, **kwargs):
        received.append(self.config.data_chunk_size)
        return real_fit(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(heterodyne_core, "fit_with_cmaes", with_chunk)
        patch.setattr(cmaes_wrapper.CMAESWrapper, "fit", spy)
        model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=25)
        config = NLSQConfig(
            per_angle_mode=mode, enable_cmaes=True, cmaes_warmstart_auto_skip=False,
            cmaes_max_iterations=2, cmaes_population_size=5, cmaes_restart_strategy="none",
            cmaes_max_restarts=0, max_nfev=2, loss="soft_l1",
        )  # fmt: skip
        return heterodyne_core.fit_nlsq_multi_phi(model, c2, phi, config), received


@pytest.mark.skipif(not heterodyne_core.HAS_CMAES, reason="cma not installed")
@pytest.mark.parametrize("mode", ["averaged", "individual"])
def test_heterodyne_chunked_search_matches_the_unchunked_search(mode: str) -> None:
    whole, whole_chunks = _heterodyne_fit(None, mode)
    chunked, chunked_chunks = _heterodyne_fit(_CHUNK, mode)
    # The solver really got each setting: the comparison is of a chunked and an unchunked search.
    assert whole_chunks and set(whole_chunks) == {None}
    assert chunked_chunks and set(chunked_chunks) == {_CHUNK}
    assert np.isfinite(chunked.chi_squared)
    np.testing.assert_allclose(chunked.parameters, whole.parameters, rtol=1e-8)
