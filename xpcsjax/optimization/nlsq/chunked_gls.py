"""Explicit chunked-GLS strategy for the ``curve_fit_large`` call sites.

``nlsq.curve_fit_large`` (nlsq >= 0.8.2) resolves its default strategy by point count:
below ``size_threshold`` (1M) it fits the whole problem with ``trf``; at or above it, it
uses the exact full-batch streaming solver, which does not support the options xpcsjax
always passes (``loss``, ``x_scale``, ``verbose``, ``tr_solver``). It then falls back to
chunked GLS with a ``UserWarning``. Chunked GLS fits each chunk separately and combines
the chunk optima by precision, so it is **not** full-batch equivalent for nonlinear,
robust-loss or bounded fits. It stays reachable from xpcsjax through an explicit
``strategy_override``, as a fallback after a better route fails, or as the heterodyne LARGE
tier when the Jacobian exceeds memory.

``chunked_gls_strategy`` makes that choice explicit without changing routing: the same
in-memory/chunked split nlsq builds from the legacy keywords, with ``exact=None`` so the
large path is the chunked one without the fallback warning. ``used_chunked_gls`` reports
whether a call actually took the chunked path, so the result can say so.
"""

from __future__ import annotations

from typing import Any, Literal

from nlsq.streaming import Auto, Chunked, InMemory

from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)

CHUNKED_GLS_KEY = "chunked_gls_approximation"
CHUNKED_GLS_NOTE = (
    f"{CHUNKED_GLS_KEY}: the fit combined per-chunk optima (nlsq chunked GLS), "
    "which is not equivalent to a full-batch fit for nonlinear, robust-loss or bounded "
    "problems; parameters and covariance can differ from a single full-data solve"
)


# The sequential per-angle route likewise combines per-angle optima (inverse-variance weights);
# under a non-linear loss the combination does not minimize the loss over the full data.
SEQUENTIAL_COMBINATION_KEY = "sequential_combination_approximation"
SEQUENTIAL_COMBINATION_NOTE = (
    f"{SEQUENTIAL_COMBINATION_KEY}: the fit combined per-angle optima, which is not "
    "equivalent to one solve of the configured robust loss over all angles; parameters and "
    "covariance can differ from a full-data solve"
)


def chunked_gls_strategy(
    *,
    stability: Literal["auto", "check", False] | None = False,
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


def flag_chunked_gls(info: dict[str, Any], strategy: Auto, n_points: int) -> None:
    """Set the approximation flag on ``info`` when the call fit ``n_points`` in chunks."""
    if used_chunked_gls(strategy, n_points):
        info[CHUNKED_GLS_KEY] = True


_MARKER_NOTES = {
    CHUNKED_GLS_KEY: CHUNKED_GLS_NOTE,
    SEQUENTIAL_COMBINATION_KEY: SEQUENTIAL_COMBINATION_NOTE,
}


def approximation_markers(fit: Any) -> dict[str, bool]:
    """Return the combined-fit markers ``fit`` carries, as ``{key: True}``.

    ``fit`` is a public result (``nlsq_diagnostics``), a solver result (``metadata``) or a
    metadata dict; a marker can also travel only as its note in ``recovery_actions`` (the
    homodyne wrapper puts the chunked-GLS notice there).
    """
    tables: list[Any] = [fit] if isinstance(fit, dict) else []
    tables += [getattr(fit, name, None) for name in ("nlsq_diagnostics", "metadata")]
    notes = [str(a) for a in getattr(fit, "recovery_actions", None) or []]
    return {
        key: True
        for key in _MARKER_NOTES
        if any(isinstance(t, dict) and t.get(key) for t in tables)
        or any(a.startswith(f"{key}:") for a in notes)
    }


def marker_notes(markers: dict[str, Any]) -> list[str]:
    """Return the recovery note of each marker set in ``markers``."""
    return [note for key, note in _MARKER_NOTES.items() if markers.get(key)]


def surface_chunked_gls_diagnostics(info: Any, diagnostics: dict[str, Any]) -> list[str]:
    """Flag ``diagnostics`` and return the recovery actions for a fit that is flagged in ``info``.

    ``info`` is the metadata of the solver result that supplied the returned parameters (or
    ``None`` when a global escape or a floor revert supplied them): the public result then
    says, like every other chunked-GLS route, that its parameters combine per-chunk optima.
    """
    actions = surface_chunked_gls(info, [])
    if actions:
        diagnostics[CHUNKED_GLS_KEY] = True
    return actions or []


def surface_chunked_gls(info: Any, recovery_actions: list[str] | None) -> list[str] | None:
    """Log the approximation note and append it to ``recovery_actions`` when ``info`` is flagged."""
    if not (isinstance(info, dict) and info.get(CHUNKED_GLS_KEY)):
        return recovery_actions
    logger.warning(CHUNKED_GLS_NOTE)
    return [*(recovery_actions or []), CHUNKED_GLS_NOTE]
