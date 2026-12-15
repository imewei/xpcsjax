"""Unknown ``loss`` names are rejected at load and at the public fit entry."""

from __future__ import annotations

import numpy as np
import pytest

import xpcsjax  # noqa: F401  (sets JAX env before any JAX import)
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import fit_nlsq
from xpcsjax.optimization.nlsq.config import VALID_LOSS_FUNCTIONS, resolve_loss_name
from xpcsjax.optimization.nlsq.config import NLSQConfig as HomodyneNLSQConfig
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig as HeterodyneNLSQConfig

BAD_NAMES = ["bogus", "Soft_L1", "SOFT_L1", ""]
LOADERS = [HomodyneNLSQConfig, HeterodyneNLSQConfig]
MODES = ["laminar_flow", "two_component"]


def _cfg(mode: str, **nlsq: object) -> ConfigManager:
    return ConfigManager(config_override={"analysis_mode": mode, "optimization": {"nlsq": nlsq}})


def _data() -> dict:
    return {"c2_exp": np.ones((1, 4, 4)), "phi_angles_list": np.array([0.0])}


def test_resolver_missing_or_null_is_soft_l1():
    assert resolve_loss_name(None) == "soft_l1"


@pytest.mark.parametrize("name", sorted(VALID_LOSS_FUNCTIONS))
def test_resolver_accepts_every_valid_name(name):
    assert resolve_loss_name(name) == name


@pytest.mark.parametrize("name", [*BAD_NAMES, 3, ["soft_l1"]])
def test_resolver_rejects_bad_value_naming_it_and_the_valid_set(name):
    with pytest.raises(ValueError) as exc:
        resolve_loss_name(name)
    assert repr(name) in str(exc.value)
    for valid in VALID_LOSS_FUNCTIONS:
        assert valid in str(exc.value)


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("name", BAD_NAMES)
def test_loader_rejects_bad_loss(loader, name):
    with pytest.raises(ValueError, match="loss"):
        loader.from_dict({"loss": name})


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("name", sorted(VALID_LOSS_FUNCTIONS))
def test_loader_accepts_every_valid_name(loader, name):
    assert loader.from_dict({"loss": name}).loss == name


@pytest.mark.parametrize("loader", LOADERS)
def test_loader_absent_or_null_loss_is_soft_l1(loader):
    assert loader.from_dict({}).loss == "soft_l1"
    assert loader.from_dict({"loss": None}).loss == "soft_l1"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", BAD_NAMES)
def test_fit_nlsq_rejects_bad_loss_before_dispatch(mode, name):
    with pytest.raises(ValueError, match="loss"):
        fit_nlsq(_data(), _cfg(mode, loss=name))


@pytest.mark.parametrize("name", BAD_NAMES)
def test_fit_nlsq_jax_rejects_bad_loss(name):
    with pytest.raises(ValueError, match="loss"):
        fit_nlsq_jax(_data(), _cfg("laminar_flow", loss=name))
