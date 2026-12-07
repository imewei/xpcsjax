"""A rejected ``regularization.mode`` is a config error, never a quiet fallback."""

from __future__ import annotations

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.exceptions import AntiDegeneracyConfigError
from xpcsjax.optimization.nlsq import core
from xpcsjax.optimization.nlsq.heterodyne_stratified_ls import (
    _emit_anti_degeneracy_parity_banners,
)


@pytest.mark.parametrize(("mode", "expected"), [("adaptive", "relative"), ("tikhonov", "absolute")])
def test_two_component_names_still_build_the_banner_controller(mode, expected):
    block = {"regularization": {"mode": mode}}

    controller = _emit_anti_degeneracy_parity_banners(
        anti_degeneracy_dict=block, phi_deg=np.array([0.0, 45.0, 90.0]), n_physical=14
    )

    assert controller is not None
    assert controller.config.regularization_mode == expected
    assert block == {"regularization": {"mode": mode}}  # the caller's dict is untouched


@pytest.mark.parametrize(
    ("entry", "nlsq"),
    [
        (core.fit_nlsq_jax, {}),
        (core.fit_nlsq_multistart, {"multi_start": {"enable": True, "n_starts": 3}}),
        (core.fit_nlsq_cmaes, {"cmaes": {"enable": True}}),
    ],
    ids=["standard", "multistart", "cmaes"],
)
def test_every_homodyne_entry_rejects_a_typo(entry, nlsq):
    nlsq = {**nlsq, "anti_degeneracy": {"regularization": {"mode": "Relative"}}}
    config = base._config("laminar_flow", extra_top={"optimization": {"nlsq": nlsq}})
    data = base._synthetic_data("laminar_flow", n_t=10, n_phi=3)

    with pytest.raises(AntiDegeneracyConfigError, match="regularization.mode"):
        entry(data, ConfigManager(config_override=config))


def test_multistart_worker_does_not_turn_the_error_into_a_failed_start(monkeypatch):
    def boom(*args, **kwargs):
        raise AntiDegeneracyConfigError("regularization.mode='x'")

    monkeypatch.setattr(core, "fit_nlsq_jax", boom)
    config = ConfigManager(config_override=base._config("laminar_flow"))
    worker = core._SingleFitWorker(config, True, "laminar_flow")
    data = base._synthetic_data("laminar_flow", n_t=10, n_phi=3)

    with pytest.raises(AntiDegeneracyConfigError):
        worker(data, np.ones(len(core._get_param_names("laminar_flow"))))
