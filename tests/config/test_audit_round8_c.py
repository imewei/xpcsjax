"""Regression tests for audit round 8, batch C.

* Heterodyne flat ``initial_parameters`` with mismatched names/values lengths
  must raise instead of silently falling back to registry defaults.
* Heterodyne grouped ``parameters.<group>.<param>`` given as a non-mapping must
  raise instead of being silently ignored.
* Spawned multistart workers must not inherit OpenMP binding variables.
"""

from __future__ import annotations

import os

import pytest

from xpcsjax.config.heterodyne_parameter_space import ParameterSpace


def test_flat_initial_parameters_length_mismatch_raises() -> None:
    config = {"initial_parameters": {"parameter_names": ["v0", "f0"], "values": [1.0]}}
    with pytest.raises(ValueError, match="length mismatch"):
        ParameterSpace.from_config(config)


def test_flat_initial_parameters_matching_lengths_still_apply() -> None:
    config = {"initial_parameters": {"parameter_names": ["v0", "f0"], "values": [1.5, 0.25]}}
    space = ParameterSpace.from_config(config)
    assert space.values["v0"] == 1.5
    assert space.values["f0"] == 0.25


@pytest.mark.parametrize("bad", [5000.0, "5000", [1.0, 2.0], None])
def test_grouped_non_mapping_param_raises(bad: object) -> None:
    config = {"parameters": {"reference": {"D0_ref": bad}}}
    with pytest.raises(ValueError, match=r"parameters\.reference\.D0_ref"):
        ParameterSpace.from_config(config)


def test_grouped_mapping_param_still_applies() -> None:
    config = {"parameters": {"reference": {"D0_ref": {"value": 4321.0}}}}
    space = ParameterSpace.from_config(config)
    assert space.values["D0_ref"] == 4321.0


def test_pool_worker_init_clears_omp_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    from xpcsjax.optimization.nlsq.multistart import _pool_worker_init_concurrency

    monkeypatch.setenv("OMP_PROC_BIND", "true")
    monkeypatch.setenv("OMP_PLACES", "cores")
    monkeypatch.delenv("XPCSJAX_FIT_CONCURRENCY", raising=False)
    _pool_worker_init_concurrency(4)
    assert "OMP_PROC_BIND" not in os.environ
    assert "OMP_PLACES" not in os.environ
    monkeypatch.delenv("XPCSJAX_FIT_CONCURRENCY", raising=False)
