"""JAX robust loss ``rho`` and cost for the scipy/nlsq losses (``f_scale`` fixed at 1.0).

``robust_cost(r, loss) = sum(rho(r**2))`` is the same convention as the host
``covariance.robust_scale_residual_jacobian`` cost (nlsq's ``2 * res.cost``).
``rho`` is evaluated from ``|r|`` in two ranges so it neither cancels for tiny
residuals nor overflows ``r**2`` for huge ones, and stays differentiable.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import jax.numpy as jnp
import numpy as np

_LOSSES = ("linear", "soft_l1", "huber", "cauchy", "arctan")


def rho(loss: str, r: jnp.ndarray) -> jnp.ndarray:
    """Per-element ``rho(r**2)`` (``f_scale = 1``); ``r**2`` for ``linear``."""
    if loss not in _LOSSES:
        raise ValueError(f"unknown robust loss {loss!r}")
    r = jnp.asarray(r, dtype=jnp.float64)
    if loss == "linear":
        return r * r
    a = jnp.abs(r)
    small = a <= 1.0
    # Each `where` branch gets a safe input where it is not selected, so no
    # gradient passes through 0/0 or inf*0.
    s = jnp.where(small, a, 0.5)
    b = jnp.where(small, 2.0, a)
    z = s * s
    if loss == "soft_l1":
        lo = 2.0 * (z / (jnp.sqrt(1.0 + z) + 1.0))  # no cancellation near 0
        hi = 2.0 * (jnp.hypot(1.0, b) - 1.0)
    elif loss == "huber":
        lo = z
        hi = 2.0 * b - 1.0
    elif loss == "cauchy":
        lo = jnp.log1p(z)
        hi = 2.0 * jnp.log(jnp.hypot(1.0, b))
    else:  # arctan
        lo = jnp.arctan(z)
        hi = jnp.pi / 2.0 - jnp.arctan((1.0 / b) ** 2)  # bounded; arctan(b**2) overflows
    return jnp.where(small, lo, hi)


def robust_cost(r: jnp.ndarray, loss: str) -> jnp.ndarray:
    """Scalar ``sum(rho(r))``; ``nan`` if any entry of ``r`` is ``nan`` or ``±inf``.

    The input is checked first because ``rho(inf)`` is finite for ``cauchy``
    and ``arctan``. Traceable under ``jit`` and ``grad``.
    """
    r = jnp.asarray(r, dtype=jnp.float64)
    total = jnp.sum(rho(loss, r))
    return jnp.where(jnp.all(jnp.isfinite(r)), total, jnp.nan)


def host_cost(r: Any, loss: str) -> float:
    """``float(robust_cost(r, loss))``; for ``linear`` the plain ``sum(r**2)`` (no JAX round trip)."""
    r = np.asarray(r, dtype=np.float64)
    if loss == "linear":
        return float(np.sum(r**2))
    return float(robust_cost(jnp.asarray(r), loss))


def keeps_candidate(candidate_cost: float, baseline_cost: float, tol: float, loss: str) -> bool:
    """Keep-better gate for an ``execute_layers`` candidate: ``cost <= baseline * (1 + tol)``.

    Under a non-linear loss a non-finite cost is an ineligible candidate (a layer fit that is
    incomplete, non-finite or has a non-finite objective): it never displaces a finite
    incumbent, and a finite candidate always displaces a non-finite incumbent. ``linear`` keeps
    the bare comparison, which keeps a ``NaN`` incumbent.
    """
    if loss != "linear":
        if not math.isfinite(candidate_cost):
            return False
        if not math.isfinite(baseline_cost):
            return True
    return candidate_cost <= baseline_cost * (1.0 + tol)


def layer_candidate_cost(
    cost: float, parameters: np.ndarray, layer_objective: float | None, loss: str
) -> float:
    """Return ``cost`` for an ``execute_layers`` candidate, or ``inf`` when it is ineligible.

    Under a non-linear loss a candidate whose parameters or whose layer's own objective
    (``None``: not reported) are not finite is ineligible. ``linear`` returns ``cost``.
    """
    if loss != "linear" and not (
        np.all(np.isfinite(np.asarray(parameters, dtype=np.float64)))
        and (layer_objective is None or math.isfinite(layer_objective))
    ):
        return math.inf
    return cost


def data_cost(
    parameters: np.ndarray,
    native_cost: float | None,
    residual_fn: Callable[[np.ndarray], np.ndarray] | None,
    loss: str,
) -> float:
    """Return the configured ``loss`` cost of the data-only residual at ``parameters``.

    ``inf`` marks an ineligible candidate: non-finite parameters, a non-finite cost reported by
    the solver itself, a non-finite data residual, or one whose sum of squares (the published
    ``chi_squared``) overflows.
    """
    params = np.asarray(parameters, dtype=np.float64)
    if residual_fn is None or not np.all(np.isfinite(params)):
        return math.inf
    if native_cost is not None and not math.isfinite(native_cost):
        return math.inf
    residual = np.asarray(residual_fn(params), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        if not np.isfinite(np.sum(residual**2)):
            return math.inf
    cost = host_cost(residual, loss)
    return cost if math.isfinite(cost) else math.inf


# Private carrier of a candidate's data-only cost on a result object. It is not a dataclass
# field (no public result field is added): a producer sets it only when an internal caller asks
# (``rank_cost``), and that caller removes it with ``take_cost`` before anything is published.
COST_ATTR = "_candidate_cost"


_RANKING = ContextVar("xpcsjax_rank_candidate_cost", default=False)


@contextmanager
def ranking_costs() -> Iterator[None]:
    """Ask every fit run inside this block to attach its data-only cost (``take_cost`` reads it)."""
    token = _RANKING.set(True)
    try:
        yield
    finally:
        _RANKING.reset(token)


def solve_applies_loss(metadata: Any) -> bool:
    """Whether the two_component solve with this ``metadata`` minimized the configured loss.

    The fallback wrapper's STREAMING tier (``NLSQStrategy.STREAMING``) minimizes plain least
    squares, so its fit ranks as unscored. ``None`` (no solve supplied the vector) is loss-aware.
    """
    return not (isinstance(metadata, dict) and metadata.get("strategy") == "streaming")


def retained_solve_metadata(
    metadata: dict[str, Any],
    escape_tag: str | None,
    floor_reverted: bool,
    candidate_markers: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return the metadata of the solve whose vector is the one returned.

    That is the plain solve's ``metadata``, unless a floor revert (``None``: x0 came from no
    solve) or an adopted escape candidate replaced it; an adopted candidate brings its own
    ``candidate_markers`` (``None`` when it carries none). An escape that kept the warm start
    (``*_warmstart_kept``, ``cmaes_warmstart_auto_skip``) returns the solve's vector.
    """
    if escape_tag == "cmaes_warmstart_auto_skip":
        return metadata
    if escape_tag is not None and not escape_tag.endswith("_warmstart_kept"):
        return candidate_markers or None
    if floor_reverted:
        return None
    return metadata


def stamp_fit(
    result: Any,
    parameters: np.ndarray,
    residual_fn: Callable[[np.ndarray], np.ndarray],
    loss: str,
    native_cost: float | None = None,
    *,
    loss_aware: bool,
) -> Any:
    """Attach the data-only cost of ``parameters`` to ``result`` when ranking was requested.

    ``native_cost`` is the solver's own objective, if any (``inf`` marks a fit the backend
    rejected). ``loss_aware`` says whether the solve that produced ``parameters`` minimized
    ``loss``; when it did not, nothing is attached and the fit ranks as unscored. A no-op under
    ``linear`` and outside :func:`ranking_costs`; returns ``result``.
    """
    if loss_aware and loss != "linear" and _RANKING.get():
        result.__dict__[COST_ATTR] = data_cost(parameters, native_cost, residual_fn, loss)
    return result


def cost_tier(cost: float | None) -> int:
    """Rank tier of a candidate's configured-loss cost: lower ranks first.

    0 = a finite cost (scored), 1 = no cost (unscored, still a valid fit, R6), 2 = a non-finite
    cost (ineligible).
    """
    if cost is None:
        return 1
    return 0 if math.isfinite(cost) else 2


def stamp_cost(
    result: Any,
    residual: np.ndarray,
    loss: str,
    *,
    loss_aware: bool,
    native_cost: float | None = None,
) -> None:
    """Attach the configured ``loss`` cost of ``residual`` to ``result``, by ``data_cost``'s rules.

    ``inf`` marks an ineligible fit: a non-finite residual, one whose sum of squares (the
    published chi-squared) overflows, or a non-finite ``native_cost`` (the backend rejected the
    solve). Nothing is attached when the producing solve was not ``loss_aware`` (unscored).
    """
    if loss_aware:
        r = np.asarray(residual, dtype=np.float64)
        result.__dict__[COST_ATTR] = data_cost(np.zeros(0), native_cost, lambda _p: r, loss)


def take_cost(result: Any) -> float | None:
    """Remove and return the carried cost; ``None`` when the producer supplied none."""
    carrier = getattr(result, "__dict__", None)  # a result without attributes carries nothing
    cost = None if carrier is None else carrier.pop(COST_ATTR, None)
    return None if cost is None else float(cost)
