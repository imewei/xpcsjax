"""A15: --quiet must reach the solver progress settings of both analysis families."""

from types import SimpleNamespace

import pytest

from xpcsjax.optimization.nlsq.config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig as HeterodyneConfig
from xpcsjax.service.fit import FitOverrides, apply_overrides


def _apply(mode, overrides):
    options = {"verbose": 2, "progress": {"enable": True, "verbose": 2}}
    manager = SimpleNamespace(config={"analysis_mode": mode, "optimization": {"nlsq": options}})
    apply_overrides(manager, overrides)
    return options


@pytest.mark.parametrize("mode", ["laminar_flow", "static_isotropic"])
def test_quiet_silences_homodyne_solver_and_progress_bar(mode):
    parsed = NLSQConfig.from_dict(_apply(mode, FitOverrides(quiet=True)))
    assert parsed.verbose == 0 and not parsed.enable_progress_bar


def test_quiet_silences_heterodyne_solver():
    assert (
        HeterodyneConfig.from_dict(_apply("two_component", FitOverrides(quiet=True))).verbose == 0
    )


def test_verbose_raises_homodyne_progress_verbosity_without_touching_enable():
    options = {"progress": {"enable": False}}
    manager = SimpleNamespace(config={"optimization": {"nlsq": options}})
    apply_overrides(manager, FitOverrides(verbose=True))
    parsed = NLSQConfig.from_dict(options)
    assert parsed.verbose == 2 and parsed.enable_progress_bar is False
