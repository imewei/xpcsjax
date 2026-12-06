"""A7: an OOM on the >=1M stratified-LS route must propagate, not fall
through to the dense in-memory ``curve_fit_large`` path.

The dense fallback re-materializes the full, unchunked residual/Jacobian --
strictly MORE memory than the stratified route that just raised
``MemoryError``. Falling through there only guarantees a second, worse OOM
after burning the time of the first attempt. ``ValueError``/``RuntimeError``/
``OSError`` are still genuinely recoverable and keep falling through.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper


class _FakeStratifiedData:
    """Minimal stand-in for angle-stratified data: only what the wrapper
    touches before dispatching to ``_fit_with_stratified_least_squares`` --
    ``phi_flat``/``g2_flat`` sized to trigger the >=1M stratified-LS gate."""

    def __init__(self, n_phi: int, n_per_angle: int) -> None:
        phi = np.linspace(0.0, 180.0, n_phi, endpoint=False)
        self.phi_flat = np.repeat(phi, n_per_angle)
        self.g2_flat = np.zeros(n_phi * n_per_angle)
        # The route refuses rows whose t1 and t2 hold different times.
        self.t1_flat = self.t2_flat = np.tile(np.arange(n_per_angle, dtype=float), n_phi)
        self.dt = 0.1  # the configured dt; the route refuses rows built from another


class _FakeConfig:
    def __init__(self) -> None:
        # dt is loaded from the configuration; the fit has no default for it
        self.config: dict = {"analyzer_parameters": {"dt": 0.1}}


def _force_standard(monkeypatch) -> None:
    def _fixed(n_points, n_params, *args, **kwargs):
        return StrategyDecision(
            strategy=NLSQStrategy.STANDARD,
            threshold_gb=1e9,
            index_memory_gb=0.0,
            peak_memory_gb=0.0,
            reason="forced standard",
        )

    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", _fixed)


def _make_wrapper_and_fit_kwargs(monkeypatch, n_phi=5, n_physical=3):
    _force_standard(monkeypatch)
    stratified = _FakeStratifiedData(n_phi=n_phi, n_per_angle=250_000)  # >=1M points
    monkeypatch.setattr(
        NLSQWrapper, "_apply_stratification_if_needed", lambda self, *a, **k: stratified
    )
    initial_params = np.zeros(n_physical + 2)  # compact [physical | contrast, offset]
    lower = np.full(n_physical + 2, -1.0)
    upper = np.full(n_physical + 2, 1.0)
    return dict(
        data=SimpleNamespace(),  # the fit sets dt and L from the config on a copy
        config=_FakeConfig(),
        initial_params=initial_params,
        bounds=(lower, upper),
        analysis_mode=AnalysisMode.STATIC_ANISOTROPIC,
        per_angle_scaling=True,
    )


def test_memory_error_propagates_instead_of_falling_through(monkeypatch):
    fit_kwargs = _make_wrapper_and_fit_kwargs(monkeypatch)
    monkeypatch.setattr(
        NLSQWrapper,
        "_fit_with_stratified_least_squares",
        lambda self, *a, **k: (_ for _ in ()).throw(MemoryError("simulated OOM")),
    )
    wrapper = NLSQWrapper()
    with pytest.raises(MemoryError):
        wrapper.fit(**fit_kwargs)


def test_value_error_still_falls_through_to_dense_path(monkeypatch):
    """Non-memory failures are still recoverable: ``run_stratified_ls_route``
    catches (ValueError, RuntimeError, OSError) and returns ``None`` to tell
    ``NLSQWrapper.fit`` to fall through to the standard in-memory path
    (xpcsjax/optimization/nlsq/wrapper_stratified_route.py:632-638). The
    fall-through's first act back in ``fit()`` is
    ``self._prepare_xy_data(stratified_data)`` (wrapper.py:1157, immediately
    after the ``stratified_result is not None`` gate) -- monkeypatch THAT to
    raise a sentinel so the test proves the dense path was actually reached,
    rather than merely checking that some later, unrelated error surfaced
    (``pytest.raises(Exception)`` + a string-absence check would also pass if
    the injected ValueError leaked out unhandled)."""
    fit_kwargs = _make_wrapper_and_fit_kwargs(monkeypatch)
    monkeypatch.setattr(
        NLSQWrapper,
        "_fit_with_stratified_least_squares",
        lambda self, *a, **k: (_ for _ in ()).throw(ValueError("recoverable")),
    )
    monkeypatch.setattr(
        NLSQWrapper,
        "_prepare_xy_data",
        lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("dense-reached")),
    )
    wrapper = NLSQWrapper()
    with pytest.raises(RuntimeError, match="dense-reached"):
        wrapper.fit(**fit_kwargs)
