"""A rejected ``regularization.mode`` is a config error, never a quiet fallback."""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.exceptions import AntiDegeneracyConfigError
from xpcsjax.optimization.nlsq.core import fit_nlsq_cmaes
from xpcsjax.optimization.nlsq.heterodyne_stratified_ls import (
    _emit_anti_degeneracy_parity_banners,
)


def test_typo_raises_out_of_the_stratified_route(monkeypatch):
    """It used to be caught there, and the fit moved to the standard path."""
    original = base._config

    def with_typo(*args, **kwargs):
        config = original(*args, **kwargs)
        nlsq = config.setdefault("optimization", {}).setdefault("nlsq", {})
        nlsq["anti_degeneracy"] = {"regularization": {"mode": "Relative"}}
        return config

    monkeypatch.setattr(base, "_config", with_typo)

    with pytest.raises(AntiDegeneracyConfigError, match="regularization.mode"):
        base.test_fixed_parameter_survives_stratified_ls_fit(monkeypatch)


@pytest.mark.parametrize(("mode", "expected"), [("adaptive", "relative"), ("tikhonov", "absolute")])
def test_two_component_names_still_build_the_banner_controller(mode, expected):
    block = {"regularization": {"mode": mode}}

    controller = _emit_anti_degeneracy_parity_banners(
        anti_degeneracy_dict=block, phi_deg=np.array([0.0, 45.0, 90.0]), n_physical=14
    )

    assert controller is not None
    assert controller.config.regularization_mode == expected
    assert block == {"regularization": {"mode": mode}}  # the caller's dict is untouched


def test_typo_raises_out_of_the_cmaes_route():
    """It used to come back as a generic "CMA-ES optimization failed" result."""
    config = base._config(
        "laminar_flow",
        extra_top={
            "optimization": {
                "nlsq": {
                    "cmaes": {"enable": True},
                    "anti_degeneracy": {"regularization": {"mode": "Relative"}},
                }
            }
        },
    )
    data = base._synthetic_data("laminar_flow", n_t=10, n_phi=3)

    with pytest.raises(AntiDegeneracyConfigError, match="regularization.mode"):
        fit_nlsq_cmaes(data, ConfigManager(config_override=config))
