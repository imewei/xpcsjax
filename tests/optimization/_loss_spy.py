"""Native-loss spy: record the ``loss`` of every nlsq ``LeastSquares.least_squares`` solve.

``CurveFit.curve_fit`` (the heterodyne adapter) and the homodyne stratified route both end in
``LeastSquares.least_squares``, so one patch sees every solve, polish restarts included.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from nlsq.core.least_squares import LeastSquares

_SIGNATURE = inspect.signature(LeastSquares.least_squares)


@contextmanager
def record_nlsq_solves() -> Iterator[list[tuple[str, str]]]:
    """Yield a list that receives ``(method, loss)`` of each ``least_squares`` call, in order."""
    solves: list[tuple[str, str]] = []
    original = LeastSquares.least_squares
    signature = _SIGNATURE  # not ``original``'s: under a nested spy that is a ``*args`` wrapper

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        solves.append((bound.arguments["method"], bound.arguments["loss"]))
        return original(self, *args, **kwargs)

    LeastSquares.least_squares = spy  # type: ignore[method-assign]
    try:
        yield solves
    finally:
        LeastSquares.least_squares = original  # type: ignore[method-assign]


@contextmanager
def record_nlsq_calls() -> Iterator[list[dict[str, Any]]]:
    """Yield a list that receives each ``least_squares`` call's bound arguments and ``result``.

    The reference check replays the residual (``fun`` with ``args``/``kwargs``, or ``fun`` on
    ``xdata``/``ydata``/``data_mask``), the start ``x0`` and the ``bounds`` of a call in SciPy.
    """
    calls: list[dict[str, Any]] = []
    original = LeastSquares.least_squares
    signature = _SIGNATURE  # not ``original``'s: under a nested spy that is a ``*args`` wrapper

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        call = dict(bound.arguments)
        call.pop("self")
        result = original(self, *args, **kwargs)
        calls.append({**call, "result": result})
        return result

    LeastSquares.least_squares = spy  # type: ignore[method-assign]
    try:
        yield calls
    finally:
        LeastSquares.least_squares = original  # type: ignore[method-assign]


@contextmanager
def record_nlsq_loss() -> Iterator[list[str]]:
    """Yield a list that receives the ``loss`` of each ``least_squares`` call, in call order."""
    losses: list[str] = []
    original = LeastSquares.least_squares
    signature = _SIGNATURE  # not ``original``'s: under a nested spy that is a ``*args`` wrapper

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        losses.append(bound.arguments["loss"])
        return original(self, *args, **kwargs)

    LeastSquares.least_squares = spy  # type: ignore[method-assign]
    try:
        yield losses
    finally:
        LeastSquares.least_squares = original  # type: ignore[method-assign]


def configured_cost_of(calls: list[dict[str, Any]]) -> Any:
    """``cost(parameters, loss)``: configured-loss cost of the data residual of the first recorded solve.

    ``calls`` comes from :func:`record_nlsq_calls` around a fit with the layers off, so its first
    solve is the baseline over the data rows only. ``loss="linear"`` gives the plain sum of squares
    (the published ``chi_squared`` / ``final_cost``), which lets a test check the replay itself.
    """
    import numpy as np

    from tests.optimization.test_unified_loss_reference import _residual
    from xpcsjax.optimization.nlsq.robust_loss import host_cost

    residual = _residual(calls[0])

    def cost(parameters: Any, loss: str) -> float:
        return host_cost(np.asarray(residual(np.asarray(parameters, dtype=np.float64))), loss)

    return cost
