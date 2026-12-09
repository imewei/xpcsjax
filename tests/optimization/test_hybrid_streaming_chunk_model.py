"""Regression: the hybrid-streaming model callback must honour per-chunk inputs.

``AdaptiveHybridStreamingOptimizer`` hands ``func`` one chunk of the streamed
``x`` at a time. The callback used to ignore it and return full-length
predictions, so any dataset larger than ``chunk_size`` hit a shape mismatch.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs


class _NullLogger:
    def info(self, *a: Any, **k: Any) -> None:
        pass

    def warning(self, *a: Any, **k: Any) -> None:
        pass

    def error(self, *a: Any, **k: Any) -> None:
        pass


class _ChunkingOptimizer:
    """Mimics the real optimizer: slices ``data_source`` and calls ``func`` per chunk."""

    seen: list[tuple[int, int]] = []

    def __init__(self, config: Any) -> None:
        self.chunk_size = config.chunk_size

    def fit(self, *, data_source: Any, func: Any, p0: Any, **kw: Any) -> dict:
        x, y = data_source
        for start in range(0, len(y), self.chunk_size):
            x_c, y_c = x[start : start + self.chunk_size], y[start : start + self.chunk_size]
            pred = np.asarray(func(x_c, *p0))
            _ChunkingOptimizer.seen.append((pred.shape[0], y_c.shape[0]))
            assert pred.shape == y_c.shape
            # The model must reproduce the data it was built from at the true params.
            np.testing.assert_allclose(pred, y_c)
        return {"x": np.asarray(p0), "pcov": np.eye(len(p0)), "success": True}


def _config(**kw: Any) -> Any:
    d = {"regularization_factor": 1e-10, "trust_region_initial": 1.0}
    d.update(kw)
    return type("Cfg", (), d)()


@pytest.mark.parametrize("stratified", [False, True])
def test_model_fn_gathers_chunk_rows(monkeypatch: pytest.MonkeyPatch, stratified: bool) -> None:
    n = 25  # > chunk_size (10) and not a multiple of it
    xdata = np.linspace(0.0, 1.0, n)
    ydata = 2.0 * xdata + 0.5

    # Residual convention: y - model. Zero residual at the true params, so
    # predictions (= y - residual) must equal y exactly.
    class _Stratified:
        def jax_residual(self, params: Any) -> Any:
            return ydata * 0.0

    residual_fn = _Stratified() if stratified else (lambda x, *p: np.zeros(len(x)))

    monkeypatch.setattr(hs, "HYBRID_STREAMING_AVAILABLE", True)
    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", _ChunkingOptimizer)
    # The nlsq_config=None default chunk_size is 10000; force a small one.
    monkeypatch.setattr(
        hs, "HybridStreamingConfig", lambda **kw: _config(**{**kw, "chunk_size": 10})
    )
    _ChunkingOptimizer.seen = []

    hs.fit_with_hybrid_streaming_optimizer(
        residual_fn=residual_fn,
        xdata=xdata,
        ydata=ydata,
        initial_params=np.array([2.0, 0.5]),
        bounds=None,
        logger=_NullLogger(),
        nlsq_config=None,
    )
    assert [s[0] for s in _ChunkingOptimizer.seen] == [10, 10, 5]
