"""M8/M9/E4: repair_infinite_values defaults off; repairs work on read-only JAX arrays."""

from __future__ import annotations

import logging

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.data.quality_controller import DataQualityController, QualityControlConfig


def _controller() -> DataQualityController:
    return DataQualityController.__new__(DataQualityController)


def test_repair_infinite_values_defaults_to_false():
    assert QualityControlConfig().repair_infinite_values is False
    assert QualityControlConfig.from_config_dict({}).repair_infinite_values is False


def test_default_config_leaves_inf_untouched():
    from xpcsjax.data.quality_controller import (
        QualityControlResult,
        QualityControlStage,
        QualityMetrics,
    )

    ctrl = _controller()
    ctrl.quality_config = QualityControlConfig.from_config_dict({})
    data = {"c2_exp": jnp.array([[1.0, jnp.inf], [1.0, 1.0]])}
    result = QualityControlResult(
        stage=next(iter(QualityControlStage)), passed=True, metrics=QualityMetrics()
    )
    assert ctrl._apply_auto_repair(data, result) is False
    assert bool(jnp.isinf(data["c2_exp"]).any())


def test_jax_inf_repaired_stays_jax_and_warns(caplog: pytest.LogCaptureFixture):
    ctrl = _controller()
    data = {"c2_exp": jnp.array([[1.0, jnp.inf], [2.0, -jnp.inf]])}
    applied: list[str] = []
    with caplog.at_level(logging.WARNING):
        assert ctrl._repair_infinite_values(data, applied) is True
    assert isinstance(data["c2_exp"], type(jnp.zeros(1)))
    assert np.all(np.isfinite(np.asarray(data["c2_exp"])))
    assert np.asarray(data["c2_exp"])[0, 1] == 2.0
    assert np.asarray(data["c2_exp"])[1, 1] == 1.0
    assert any(
        rec.levelno == logging.WARNING
        and "c2_exp" in rec.message
        and "replaced 2 infinite" in rec.message
        for rec in caplog.records
    )


def test_jax_nan_repaired_stays_jax():
    ctrl = _controller()
    data = {"c2_exp": jnp.array([[1.0, jnp.nan], [3.0, 1.0]]), "other": jnp.array([1.0, jnp.nan])}
    assert ctrl._repair_nan_values(data, []) is True
    assert np.all(np.isfinite(np.asarray(data["c2_exp"])))
    assert np.all(np.isfinite(np.asarray(data["other"])))
    assert isinstance(data["c2_exp"], type(jnp.zeros(1)))


def test_jax_negative_correlations_repaired_stays_jax():
    ctrl = _controller()
    data = {"c2_exp": jnp.array([[1.0, -0.5], [1.0, 1.0]])}
    assert ctrl._repair_negative_correlations(data, []) is True
    assert float(np.asarray(data["c2_exp"]).min()) > 0
    assert isinstance(data["c2_exp"], type(jnp.zeros(1)))
