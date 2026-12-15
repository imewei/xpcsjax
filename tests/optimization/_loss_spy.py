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
