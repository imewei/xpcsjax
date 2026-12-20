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


# Below this |r| the transform is the identity (its error is O(r**2)); keeps the gradient finite.
_TINY = 1e-100
_EPS = float(np.finfo(np.float64).eps)


def robust_residual(r: jnp.ndarray, loss: str) -> jnp.ndarray:
    """Transform ``g`` with ``g(r)**2 == rho(r**2)``, ``g'(0) == 1`` and a finite gradient everywhere.

    ``linear`` returns ``r`` unchanged. A non-finite entry stays non-finite (``rho`` of ``inf``
    is finite for ``cauchy`` and ``arctan``). Traceable under ``jit`` and ``grad``.
    """
    if loss not in _LOSSES:
        raise ValueError(f"unknown robust loss {loss!r}")
    r = jnp.asarray(r, dtype=jnp.float64)
    if loss == "linear":
        return r
    finite = jnp.isfinite(r)
    a = jnp.where(finite, jnp.abs(r), 1.0)
    tiny = a < _TINY
    safe = jnp.where(tiny, 1.0, a)  # sqrt has no finite slope at 0
    g = jnp.where(tiny, r, jnp.sign(r) * jnp.sqrt(rho(loss, safe)))
    return jnp.where(finite, g, r)


def _rho_derivatives(loss: str, z: jnp.ndarray) -> tuple[Any, Any]:
    """``(rho', rho'')`` at ``z = r**2``: the JAX mirror of ``covariance._rho`` (first two orders)."""
    if loss == "huber":
        big = z > 1.0
        tail = jnp.where(big, z, 1.0)
        return tail**-0.5, jnp.where(big, -0.5 * tail**-1.5, 0.0)
    if loss == "soft_l1":
        t = 1.0 + z
        return t**-0.5, -0.5 * t**-1.5
    if loss == "cauchy":
        return 1.0 / (1.0 + z), -1.0 / (1.0 + z) ** 2
    # arctan. For z > 1 use u = 1 / z: z**2 and 2 * z overflow near the float64 maximum, and
    # inf / inf is nan, which would bypass the curvature floor.
    big = z > 1.0
    u = 1.0 / jnp.where(big, z, 1.0)
    zs = jnp.where(big, 1.0, z)
    rho1 = jnp.where(big, u**2 / (1.0 + u**2), 1.0 / (1.0 + zs**2))
    rho2 = jnp.where(big, -2.0 * u**3 / (1.0 + u**2) ** 2, -2.0 * zs / (1.0 + zs**2) ** 2)
    return rho1, rho2


def robust_scale(
    f: jnp.ndarray, J: jnp.ndarray, loss: str
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """``(f_scaled, J_scaled, cost)``: JAX mirror of ``covariance.robust_scale_residual_jacobian``.

    ``cost = sum(rho(f**2))`` is nlsq's ``2 * res.cost``; ``linear`` returns the inputs and the
    plain sum of squares. A zero residual keeps its row (scale 1). Traceable under ``jit``.
    """
    if loss not in _LOSSES:
        raise ValueError(f"unknown robust loss {loss!r}")
    f = jnp.asarray(f, dtype=jnp.float64)
    if loss == "linear":
        return f, J, jnp.sum(f * f)
    z = f * f
    rho1, rho2 = _rho_derivatives(loss, z)
    j_scale = rho1 + 2.0 * rho2 * z
    j_scale = jnp.sqrt(jnp.where(j_scale < _EPS, _EPS, j_scale))
    return f * rho1 / j_scale, J * j_scale[:, None], jnp.sum(rho(loss, f))


def damping_weights(f: jnp.ndarray, loss: str) -> jnp.ndarray:
    """Per-row weights of the out-of-core damping metric ``sum_i w_i J_ik**2`` (non-linear loss).

    ``rho' + 2 rho'' z``, the curvature ``robust_scale`` puts in ``J_scaled``, where that is at
    least the floor; ``rho'`` (always positive) where ``robust_scale`` floors it to ``_EPS``
    (huber, cauchy and arctan on large residuals), so the metric does not collapse with ``J^T J``.
    """
    z = f * f
    rho1, rho2 = _rho_derivatives(loss, z)
    curvature = rho1 + 2.0 * rho2 * z
    return jnp.where(curvature < _EPS, rho1, curvature)


def with_row_ids(x: np.ndarray) -> np.ndarray:
    """Return ``x`` (2-D grid indices) with a trailing column of row ids ``0 .. n-1``.

    The ids are what :func:`robust_streaming_model` reads; the original columns, column 0
    (nlsq's residual-weight group) and any whitening id, keep their place.
    """
    ids = np.arange(len(x), dtype=x.dtype)
    return np.column_stack([x, ids])


def robust_streaming_model(
    func: Callable[..., Any], y: Any, loss: str, group_weights: Any = None
) -> Callable[..., Any]:
    """Wrap a streaming model so nlsq's plain least squares minimizes ``sum(rho(r**2))``.

    nlsq's streaming optimizer takes ``(x, y)`` and a model ``func(x, *params)`` and forms
    ``y - func`` itself; it has no ``loss`` argument. The wrapper returns
    ``y[row] - g(y[row] - func(x, *params))`` with ``g`` = :func:`robust_residual`, so the
    optimizer's residual is ``g(r)`` and its sum of squares is the cost. The target stays the
    data (nlsq scales its starting loss by ``var(y)``: a zero target would break that).

    ``y`` is indexed by the row id of each streamed row: ``x`` itself when ``x`` is 1-D (the
    callers that stream ``arange(n)``), otherwise the last column of ``x`` (see
    :func:`with_row_ids`). ``func`` always receives ``x`` unchanged. The id is the position in
    ``y``, so a row masked out of ``y`` before the solve is simply absent from both.

    ``group_weights`` (one per group, the group being column 0 of ``x``) scales the raw residual
    by ``sqrt(w)`` before the transform, so the squared residual is ``rho(w * r**2)``.

    ``linear`` returns ``func`` itself: the optimizer call is then unchanged.
    """
    if loss == "linear":
        return func
    target = jnp.asarray(y, dtype=jnp.float64)
    root_w = None if group_weights is None else jnp.sqrt(jnp.asarray(group_weights, jnp.float64))

    def robust_model(x: Any, *params: Any) -> Any:
        x = jnp.asarray(x)
        ids = x if x.ndim == 1 else x[:, -1]
        data = target[ids.astype(jnp.result_type(int))]
        model = jnp.ravel(func(x, *params))
        # shortcut: y - g(r) cancels once |y| > 2**53 * |g(r)|; g2 data is O(1), upgrade if targets ever span 1e16.
        raw = data - model
        if root_w is not None:
            raw = root_w[x[:, 0].astype(jnp.result_type(int))] * raw
        return data - robust_residual(raw, loss)

    return robust_model


def nonfinite_fit_reason(ssr: float, cost: float | None = None) -> str | None:
    """Why a fit with this sum of squares and cost cannot be reported converged, if it cannot.

    A bounded loss keeps the cost finite where the sum of squares overflows, so the solver's own
    success flag is not enough. ``cost`` is ``None`` when the route reports none.
    """
    if np.isfinite(ssr) and (cost is None or np.isfinite(cost)):
        return None
    return f"non-finite cost or sum of squares (cost={cost}, ssr={float(ssr)})"


def streaming_fit_failure(
    model_fn: Callable[..., Any],
    x: np.ndarray,
    y: np.ndarray,
    params: np.ndarray,
    *,
    chunk_size: int,
    loss: str,
) -> str | None:
    """:func:`nonfinite_fit_reason` of ``y - model_fn(x, *params)``, summed over chunks.

    Rows are streamed ``chunk_size`` at a time, so the residual vector is never held whole. A
    non-finite parameter is a failure by itself: an unused one leaves the residuals finite.
    """
    if not np.isfinite(np.asarray(params, dtype=np.float64)).all():
        return "non-finite parameter vector"
    ssr = cost = 0.0
    for lo in range(0, len(y), chunk_size):
        r = np.asarray(y[lo : lo + chunk_size], dtype=np.float64) - np.ravel(
            np.asarray(model_fn(x[lo : lo + chunk_size], *params), dtype=np.float64)
        )
        with np.errstate(over="ignore"):  # an overflowing sum is the finding, not a warning
            ssr += float(r @ r)
        cost += host_cost(r, loss)
    return nonfinite_fit_reason(ssr, cost)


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


def ssr_is_finite(residual: Any) -> bool:
    """Whether the sum of squares of ``residual`` is finite (an overflow counts as not finite)."""
    r = np.asarray(residual, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        return bool(np.isfinite(np.sum(r**2)))


def data_cost(
    parameters: np.ndarray,
    native_cost: float | None,
    residual_fn: Callable[[np.ndarray], np.ndarray] | None,
    loss: str,
    objective_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> float:
    """Return the configured ``loss`` cost of the data-only residual at ``parameters``.

    ``inf`` marks an ineligible candidate: non-finite parameters, a non-finite cost reported by
    the solver itself, a non-finite data residual, or one whose sum of squares (the published
    ``chi_squared``) overflows. ``objective_fn`` is the residual the solve minimized when it adds
    rows (a penalty) to the data ones: a point where that one is not finite is no fit either.
    """
    params = np.asarray(parameters, dtype=np.float64)
    if residual_fn is None or not np.all(np.isfinite(params)):
        return math.inf
    if native_cost is not None and not math.isfinite(native_cost):
        return math.inf
    residual = np.asarray(residual_fn(params), dtype=np.float64)
    if not ssr_is_finite(residual):
        return math.inf
    if objective_fn is not None and not ssr_is_finite(objective_fn(params)):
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

    Every tier of the fallback wrapper minimizes it: STREAMING through ``robust_streaming_model``,
    the others natively. The function stays the single place the two_component ranking sites ask,
    so a future tier that cannot apply the loss has one place to say so. ``None`` (no solve
    supplied the vector) is loss-aware.
    """
    return True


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

    0 = a finite cost (scored), 1 = no cost (unscored, still a valid fit), 2 = a non-finite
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


def stamp_accumulated_cost(
    result: Any, cost: float, ssr: float, loss: str, *, loss_aware: bool
) -> None:
    """Attach an already accumulated ``cost`` (the out-of-core route has no residual vector).

    Same rules as :func:`stamp_cost`: ``inf`` marks a non-finite cost or a sum of squares
    ``ssr`` (the published chi-squared) that overflowed; a no-op under ``linear`` or when the
    producing solve was not ``loss_aware``. Unlike :func:`stamp_fit` it does not look at
    :func:`ranking_costs`: its caller passes a loss only when the wrapper was asked to rank
    (``_rank_cost``), the same explicit request :func:`stamp_cost` honours.
    """
    if loss_aware and loss != "linear":
        ok = math.isfinite(cost) and math.isfinite(ssr)
        result.__dict__[COST_ATTR] = float(cost) if ok else math.inf


def take_cost(result: Any) -> float | None:
    """Remove and return the carried cost; ``None`` when the producer supplied none."""
    carrier = getattr(result, "__dict__", None)  # a result without attributes carries nothing
    cost = None if carrier is None else carrier.pop(COST_ATTR, None)
    return None if cost is None else float(cost)
