"""A74: a blank ``performance:`` YAML section must not fail the homodyne wrapper."""

import pytest

from tests.optimization import test_fixed_parameters_integration as base
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax


@pytest.mark.parametrize("performance", [None, {}], ids=["null", "empty"])
def test_laminar_fit_with_a_blank_performance_section_converges(performance):
    cfg = ConfigManager(
        config_override=base._config("laminar_flow", extra_top={"performance": performance})
    )
    data = base._synthetic_data("laminar_flow", n_t=10, n_phi=3)
    assert cfg.config["performance"] == performance  # equal, not identical: the override is copied
    result = fit_nlsq_jax(data, cfg, use_adapter=False)
    assert result.convergence_status == "converged"
