"""Explicit chunked-GLS strategy for the ``curve_fit_large`` call sites.

``nlsq.curve_fit_large`` (nlsq >= 0.8.2) resolves its default strategy by point count:
below ``size_threshold`` (1M) it fits the whole problem with ``trf``; at or above it, it
uses the exact full-batch streaming solver, which does not support the options xpcsjax
always passes (``loss``, ``x_scale``, ``verbose``, ``tr_solver``). It then falls back to
chunked GLS with a ``UserWarning``. Chunked GLS fits each chunk separately and combines
the chunk optima by precision, so it is **not** full-batch equivalent for nonlinear,
robust-loss or bounded fits. It stays reachable from xpcsjax only through an explicit
``strategy_override`` or as a fallback after a better route fails.

``chunked_gls_strategy`` makes that choice explicit without changing routing: the same
in-memory/chunked split nlsq builds from the legacy keywords, with ``exact=None`` so the
large path is the chunked one without the fallback warning. ``used_chunked_gls`` reports
whether a call actually took the chunked path, so the result can say so.
"""

from __future__ import annotations

from typing import Any

from nlsq.streaming import Auto, Chunked, InMemory

CHUNKED_GLS_NOTE = (
    "chunked_gls_approximation: the fit combined per-chunk optima (nlsq chunked GLS), "
    "which is not equivalent to a full-batch fit for nonlinear, robust-loss or bounded "
    "problems; parameters and covariance can differ from a single full-data solve"
)


def chunked_gls_strategy(
    *,
    stability: Any = False,
    rescale_data: bool = True,
    size_threshold: int = 1_000_000,
    chunk_size: int | None = None,
    **solver_options: Any,
) -> Auto:
    """Build the explicit ``Auto(exact=None, ...)`` strategy for ``curve_fit_large``.

    Parameters
    ----------
    stability, rescale_data
        In-memory path settings (the chunked path ignores them), as the legacy
        ``curve_fit_large`` keywords of the same name.
    size_threshold, chunk_size
        Point count at which the chunked path starts, and its chunk size
        (``None`` lets nlsq choose).
    **solver_options
        Solver keywords (``loss``, ``x_scale``, ``ftol``, ``verbose``, ...) forwarded to
        both paths.
    """
    return Auto(
        size_threshold=size_threshold,
        in_memory=InMemory(stability=stability, rescale_data=rescale_data, options=solver_options),
        chunked=Chunked(chunk_size=chunk_size, options=solver_options),
        exact=None,
    )


def used_chunked_gls(strategy: Auto, n_points: int) -> bool:
    """Return whether ``curve_fit_large(strategy=...)`` fits ``n_points`` points in chunks."""
    return isinstance(strategy.resolve(int(n_points)), Chunked)
