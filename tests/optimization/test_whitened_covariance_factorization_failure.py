"""A failed QR or inverse inside ``data_covariance`` yields the NaN placeholder, not an exception.

The helper is shared by every robust-loss streaming caller; each of them expects a
``(covariance, unknown_reason)`` pair and flags ``covariance_is_placeholder`` from it. A
``LinAlgError`` escaping the helper would discard a completed fit.
"""

from __future__ import annotations

import logging
import types
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from tests.optimization import test_unified_loss_matrix as matrix
from tests.optimization.test_unified_loss_stage2 import (  # noqa: F401
    _STREAM_N,
    _STREAM_X,
    _STREAM_Y,
    _StreamResidual,
    adapter_streaming,
)
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as heterodyne_streaming
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened
from xpcsjax.optimization.nlsq.strategies.executors import StreamingExecutor

LOSS = "soft_l1"
FAILING = ["qr", "inv"]


class _NumpyWithFailing:
    """``numpy`` as seen by ``hybrid_streaming_whitened``, with one ``linalg`` routine failing."""

    def __init__(self, routine: str) -> None:
        def fail(*args: Any, **kwargs: Any) -> Any:
            raise np.linalg.LinAlgError(f"{routine} failed")

        public = {k: getattr(np.linalg, k) for k in dir(np.linalg) if not k.startswith("_")}
        self.linalg = types.SimpleNamespace(**{**public, routine: fail})

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)


def _break(monkeypatch: pytest.MonkeyPatch, routine: str) -> None:
    monkeypatch.setattr(whitened, "np", _NumpyWithFailing(routine))


def _line(rows: Any, a: Any, b: Any) -> Any:
    return a + b * jnp.asarray(rows)[:, 1]


@pytest.mark.parametrize("routine", FAILING)
@pytest.mark.parametrize("loss", ["linear", LOSS])
def test_helper_returns_the_placeholder(monkeypatch, routine, loss):
    x = np.column_stack([np.zeros(6), np.arange(6.0), np.arange(6.0)])
    y = np.array([0.1, 1.2, 2.1, 3.3, 4.1, 5.0])
    _break(monkeypatch, routine)
    got, why = whitened.data_covariance(
        _line, x, y, np.array([0.0, 1.0]), n_params_effective=2, chunk_size=3, loss=loss
    )
    assert got.shape == (2, 2) and np.all(np.isnan(got))
    assert why is not None and why.startswith("factorization failed")


def _executor_fit() -> Any:
    return StreamingExecutor({"chunk_size": 5000}).execute(
        _StreamResidual(),
        _STREAM_X,
        _STREAM_Y,
        np.array([2.2, 1.4]),
        (np.array([-10.0, -10.0]), np.array([10.0, 10.0])),
        LOSS,
        1.0,
        logging.getLogger("t"),
    )


@pytest.mark.parametrize("routine", FAILING)
def test_streaming_executor_keeps_the_fit(monkeypatch, routine):
    clean = _executor_fit()
    assert not clean.info.get("covariance_is_placeholder")
    _break(monkeypatch, routine)
    failed = _executor_fit()
    np.testing.assert_array_equal(failed.popt, clean.popt)
    assert np.all(np.isnan(failed.pcov))
    assert failed.info["covariance_is_placeholder"] is True


@pytest.mark.parametrize("routine", FAILING)
def test_adapter_streaming_tier_keeps_the_fit(monkeypatch, adapter_streaming, routine):  # noqa: F811
    call, _ = adapter_streaming
    clean = call(LOSS, [1.0, 0.5])
    _break(monkeypatch, routine)
    failed = call(LOSS, [1.0, 0.5])
    np.testing.assert_array_equal(failed["x"], clean["x"])
    assert np.all(np.isnan(failed["pcov"]))


# Only the inverse: the laminar averaged start (``averaged_scaling_start``) also factorizes with
# ``np.linalg.qr`` before the solve, so a failing QR would stop the fit before any covariance.
@pytest.mark.parametrize("routine", ["inv"])
def test_plain_laminar_streaming_keeps_the_fit(monkeypatch, routine):
    args = matrix._laminar_streaming_args(True)
    clean = hs.fit_with_stratified_hybrid_streaming(**args, loss=LOSS)
    _break(monkeypatch, routine)
    popt, pcov, info = hs.fit_with_stratified_hybrid_streaming(**args, loss=LOSS)
    np.testing.assert_array_equal(popt, clean[0])
    assert np.all(np.isnan(pcov))
    assert info["covariance_is_placeholder"] is True


@pytest.mark.parametrize("routine", FAILING)
def test_plain_two_component_streaming_keeps_the_fit(monkeypatch, routine):
    solve = heterodyne_streaming.fit_with_stratified_hybrid_streaming_heterodyne
    args = matrix._two_component_streaming_args(True)
    clean = solve(**args, loss=LOSS)
    _break(monkeypatch, routine)
    popt, pcov, info = solve(**args, loss=LOSS)
    np.testing.assert_array_equal(popt, clean[0])
    assert np.all(np.isnan(pcov))
    assert info["covariance_is_placeholder"] is True
