"""Chunked data passes for whitened laminar streaming fits.

xpcsjax divides data and model by sigma itself, so the solver sees an
unweighted problem. Rows are ``(phi_idx, t1_idx, t2_idx)`` grid indices.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from xpcsjax.optimization.exceptions import NLSQNoObservationsError
from xpcsjax.optimization.nlsq.covariance import rank_deficient_covariance
from xpcsjax.optimization.nlsq.data_prep import SIGMA_FLOOR, observed_sigma_mask
from xpcsjax.optimization.nlsq.data_prep import full_sigma_grid as full_sigma_grid
from xpcsjax.optimization.nlsq.results import ConvergenceStatus
from xpcsjax.optimization.nlsq.robust_loss import host_cost, robust_cost, robust_scale

logger = logging.getLogger(__name__)

# Relative cost increase over the start that is still put down to round-off.
_COST_RTOL = 1e-9


def _weight_cells(x: Any, ndim: int) -> tuple[Any, ...]:
    """Index of each row's weight: its grid cell, or its row number if 1-D."""
    if ndim == 1:
        return (x[..., 3],)
    return tuple(x[..., i] for i in range(3))


def whiten_observations(
    x_data: np.ndarray,
    y_data: np.ndarray,
    sigma_grid: np.ndarray | None,
    *,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Drop unobserved rows and divide the data by sigma.

    Parameters
    ----------
    x_data : np.ndarray
        Integer grid indices, shape ``(n, 3)``, plus a fourth column with the
        row's position in ``sigma_grid`` when that is one value per row.
    y_data : np.ndarray
        Data values, shape ``(n,)``.
    sigma_grid : np.ndarray or None
        A :func:`full_sigma_grid` result, or 1-D per-row sigma (repeated
        angles); ``None`` means unit weights.
    chunk_size : int
        Rows per pass.

    Returns
    -------
    x_kept : np.ndarray
        Indices of the observed rows.
    y_kept : np.ndarray
        Their data divided by sigma.
    inv_sigma : np.ndarray or None
        ``1 / sigma``, shaped as ``sigma_grid``, zero at or below the floor and
        where sigma is not finite.

    Raises
    ------
    NLSQNoObservationsError
        If no row is observed.
    """
    inv_sigma = None
    if sigma_grid is not None:
        inv_sigma = np.divide(
            1.0, sigma_grid, out=np.zeros(sigma_grid.shape), where=sigma_grid > SIGMA_FLOOR
        )

        def observed(rows: slice) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
            cells = _weight_cells(x_data[rows], sigma_grid.ndim)
            return cells, observed_sigma_mask(sigma_grid[cells])

        # Count first, so the kept rows are only ever held once.
        chunks = [slice(lo, lo + chunk_size) for lo in range(0, len(y_data), chunk_size)]
        n_kept = sum(int(np.count_nonzero(observed(rows)[1])) for rows in chunks)
        x_kept = np.empty((n_kept, x_data.shape[1]), x_data.dtype)
        y_kept = np.empty(n_kept, np.result_type(y_data.dtype, inv_sigma.dtype))
        end = 0
        for rows in chunks:
            cells, keep = observed(rows)
            start, end = end, end + int(np.count_nonzero(keep))
            x_kept[start:end] = x_data[rows][keep]
            y_kept[start:end] = y_data[rows][keep] * inv_sigma[cells][keep]
        x_data, y_data = x_kept, y_kept
    if len(y_data) == 0:
        raise NLSQNoObservationsError(
            "no observations: no off-diagonal row has a finite sigma above the floor",
            {"sigma_floor": SIGMA_FLOOR},
        )
    return x_data, y_data, inv_sigma


def whiten_model(model_fn: Callable[..., Any], inv_sigma: np.ndarray | None) -> Callable[..., Any]:
    """Return the model divided by sigma.

    Parameters
    ----------
    model_fn : callable
        ``model_fn(x_batch, *params)``.
    inv_sigma : np.ndarray or None
        The weights from :func:`whiten_observations`.

    Returns
    -------
    callable
        The weighted model, or ``model_fn`` itself when ``inv_sigma`` is ``None``.
    """
    if inv_sigma is None:
        return model_fn
    weights = jnp.asarray(inv_sigma)

    def weighted_model(x_batch: Any, *params: Any) -> Any:
        model = model_fn(x_batch, *params)
        # NLSQ passes the indices as float64.
        cells = tuple(i.astype(jnp.int32) for i in _weight_cells(x_batch, weights.ndim))
        return model * weights[cells].reshape(jnp.shape(model))

    return weighted_model


def weighted_cost(
    model_fn: Callable[..., Any],
    x: np.ndarray,
    y: np.ndarray,
    params: np.ndarray,
    *,
    chunk_size: int,
    loss: str = "linear",
) -> float:
    """Return the cost of already whitened data and model: ``sum(rho(r**2))`` (``linear``: SSR).

    Parameters
    ----------
    model_fn : callable
        The whitened model.
    x : np.ndarray
        Grid indices, shape ``(n, 3)``.
    y : np.ndarray
        Whitened data, shape ``(n,)``.
    params : np.ndarray
        Parameter vector of ``model_fn``.
    chunk_size : int
        Rows per pass.
    loss : str, optional
        The configured loss; ``linear`` is the plain sum of squares.

    Returns
    -------
    float
        Sum of ``rho(r**2)`` (``linear``: sum of squared residuals).
    """
    cost = 0.0
    for lo in range(0, len(y), chunk_size):
        model = np.ravel(model_fn(x[lo : lo + chunk_size], *params))
        residual = y[lo : lo + chunk_size] - model
        cost += float(residual @ residual) if loss == "linear" else host_cost(residual, loss)
    return cost


def averaged_scaling_start(
    model_fn: Callable[..., Any],
    x: np.ndarray,
    y: np.ndarray,
    params: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    *,
    chunk_size: int,
    loss: str = "linear",
) -> tuple[np.ndarray, bool]:
    """Start contrast and offset at their least-squares values for the start physics.

    Parameters
    ----------
    model_fn : callable
        The whitened model, linear in contrast and offset.
    x : np.ndarray
        Grid indices, shape ``(n, 3)``.
    y : np.ndarray
        Whitened data, shape ``(n,)``.
    params : np.ndarray
        ``[contrast, offset, *physical]``, already inside ``bounds``.
    bounds : tuple of np.ndarray or None
        Lower and upper bounds of ``params``.
    chunk_size : int
        Rows per pass.
    loss : str, optional
        The configured loss. A robust loss scores both pairs with it (``linear``: the sum of
        squares), since the least-squares pair can cost more under it.

    Returns
    -------
    start : np.ndarray
        A copy of ``params``, with the clipped least-squares pair if it is kept.
    used : bool
        Whether the pair was kept: its columns are not dependent and it costs
        strictly less than the pair in ``params`` (in the configured loss).
    """
    start = np.array(params, dtype=np.float64)
    physical = start[2:]
    # R factor of [offset column, contrast column, y], so pairs below are reversed.
    r = np.empty((0, 3))
    for lo in range(0, len(y), chunk_size):
        rows = x[lo : lo + chunk_size]
        block = np.column_stack(
            [
                np.ravel(model_fn(rows, 0.0, 1.0, *physical)),
                np.ravel(model_fn(rows, 1.0, 0.0, *physical)),
                y[lo : lo + chunk_size],
            ]
        )
        r = np.linalg.qr(np.vstack([r, block]), mode="r")
    r = np.vstack([r, np.zeros((3 - len(r), 3))])
    if not np.isfinite(r).all():
        return start, False

    a, b = r[:2, :2], r[:2, 2]
    norms = np.linalg.norm(a, axis=0)
    singular = np.linalg.svd(a / np.where(norms > 0, norms, 1.0), compute_uv=False)
    if singular[-1] <= np.finfo(np.float64).eps * max(len(y), 2) * singular[0]:
        return start, False

    pair = np.linalg.solve(a, b)[::-1]
    if bounds is not None:
        pair = np.clip(pair, bounds[0][:2], bounds[1][:2])
    if loss == "linear":
        # R[2, 2]**2 is part of every pair's cost, so it is left out of the comparison.
        if not np.sum((a @ pair[::-1] - b) ** 2) < np.sum((a @ start[1::-1] - b) ** 2):
            return start, False
    else:
        candidate = start.copy()
        candidate[:2] = pair
        costs = [
            weighted_cost(model_fn, x, y, q, chunk_size=chunk_size, loss=loss)
            for q in (candidate, start)
        ]
        if not costs[0] < costs[1]:
            return start, False
    start[:2] = pair
    return start, True


def check_streaming_result(popt: np.ndarray, start_cost: float, end_cost: float) -> None:
    """Reject a result that is non-finite or costs more than its start.

    Parameters
    ----------
    popt : np.ndarray
        The solver's vector, before projection onto the bounds.
    start_cost : float
        :func:`weighted_cost` at the start.
    end_cost : float
        :func:`weighted_cost` at the projected vector.

    Raises
    ------
    RuntimeError
        If the result is rejected.
    """
    if not (np.isfinite(popt).all() and np.isfinite(start_cost) and np.isfinite(end_cost)):
        raise RuntimeError("streaming result rejected: non-finite parameter or cost")
    if end_cost > start_cost * (1 + _COST_RTOL):
        raise RuntimeError(
            f"streaming result rejected: cost {end_cost} exceeds the start's {start_cost}"
        )


def _drop_point_fields(result: dict[str, Any]) -> None:
    """Remove the objective values the solver attached to the vector it returned."""
    for stale in ("cost", "fun", "jac"):
        result.pop(stale, None)


def keep_start_if_costlier(
    result: dict[str, Any],
    start: Any,
    bounds: Any,
    cost_of: Callable[[np.ndarray], float],
) -> bool:
    """Replace a robust solve's result by its start when the solver's vector costs more.

    The whitened route raises for this; the other plain robust solves keep the clipped start
    instead, reported ``success=False``. A non-finite vector or cost counts as costing more; a
    non-finite start cost leaves the result alone. Same relative tolerance as the whitened guard.
    An accepted result is stored as the vector that was scored (projected onto the bounds).
    Returns whether the start was kept.
    """
    start_x = np.asarray(start, dtype=np.float64)
    start_x = start_x if bounds is None else np.clip(start_x, *bounds)
    raw_x = np.asarray(result["x"], dtype=np.float64)
    end_x = raw_x if bounds is None else np.clip(raw_x, *bounds)
    start_cost, end_cost = cost_of(start_x), cost_of(end_x)
    if not np.isfinite(start_cost):
        return False
    if (
        np.isfinite(raw_x).all()
        and np.isfinite(end_cost)
        and end_cost <= start_cost * (1 + _COST_RTOL)
    ):
        result["x"] = end_x  # the vector that was scored, not the unprojected one
        if not np.array_equal(end_x, raw_x):
            _drop_point_fields(result)  # the projected point is not the one they describe
        return False
    logger.warning(
        f"Streaming result cost {end_cost:.6e} exceeds the start's {start_cost:.6e}; "
        "keeping the start."
    )
    result["x"] = start_x
    result["success"] = False
    result["message"] = "The solve raised the cost; kept the start"
    # The backend's own stop label (a budget stop, say) describes the point it left, not this one.
    result["convergence_reason"] = result["failure_reason"] = "cost_raised_kept_start"
    result.pop("status", None)  # a budget stop's status code (0) says the same about the old point
    _drop_point_fields(result)  # the iterate's own values describe the discarded point
    return True


def layer2_keep_iterate(
    start: Any,
    iterate: Any,
    full_cost: Callable[[np.ndarray], float],
    data_cost: Callable[[np.ndarray], float] | None = None,
    sum_of_squares: Callable[[np.ndarray], float] | None = None,
) -> tuple[bool, str | None, float]:
    """Decide between a robust layer-2 start and its result: ``(keep_iterate, failure, objective)``.

    A point is eligible when its parameters, its FULL objective (the layer-3 penalty included)
    and its published sum of squares (``sum_of_squares``, the chi-squared numerator) are finite;
    an ineligible point never wins. Eligible points are ranked by the DATA-ONLY cost
    (``data_cost``; the full cost when the penalty is off), with the same tolerance as the other
    descent guards. Only the iterate eligible: it wins. Only the start eligible: the start is
    kept and ``failure`` names the iterate's non-finite value. The iterate costing more data: the
    start is kept (``failure`` None). Neither eligible: the start is kept and ``failure`` names
    the non-finite value. ``objective`` is the full objective at the retained point.
    """
    start_x = np.asarray(start, dtype=np.float64)
    end_x = np.asarray(iterate, dtype=np.float64)

    def _bad_value(x: np.ndarray, full: float) -> float | None:
        """Return the first non-finite value that makes the point ineligible, else None."""
        if not np.isfinite(x).all():
            return float("nan")
        if not np.isfinite(full):
            return full
        ssr = None if sum_of_squares is None else float(sum_of_squares(x))
        return None if ssr is None or np.isfinite(ssr) else ssr

    start_full = float(full_cost(start_x))
    end_full = float(full_cost(end_x))
    start_bad = _bad_value(start_x, start_full)
    end_bad = _bad_value(end_x, end_full)
    start_ok, end_ok = start_bad is None, end_bad is None
    if end_ok and not start_ok:
        return True, None, end_full
    if end_ok:
        start_data = start_full if data_cost is None else float(data_cost(start_x))
        end_data = end_full if data_cost is None else float(data_cost(end_x))
        if end_data <= start_data * (1 + _COST_RTOL):
            return True, None, end_full
        logger.warning(
            f"Layer 2 data cost {end_data:.6e} exceeds the start's {start_data:.6e}; "
            "keeping the start."
        )
    if start_ok:
        if not end_ok:
            reason = f"non-finite layer-2 objective or sum of squares ({end_bad}) at the result"
            return False, f"{reason}; kept the start", start_full
        return False, None, start_full
    reason = f"non-finite layer-2 objective or sum of squares ({start_bad}) at the returned point"
    return False, reason, start_full


def sigma_weighted_residuals(residuals: Any, sigma: Any | None) -> Any:
    """Per-point residuals divided by sigma, EXCLUDING invalid points.

    Mirrors the safe_sigma/valid_sigma EPS-guard convention used in
    strategies/residual_jit.py EXACTLY: points with sigma <= EPS are excluded
    from the loss entirely (residual set to zero for that point, matching
    residual_jit.py's `jnp.where(valid_sigma, (obs-theory)/safe_sigma, 0.0)`)
    rather than falling back to the raw unweighted residual, which would be a
    materially different (and uncited) aggregation behavior. When sigma is
    None, this is the identity (residuals unchanged), so an unweighted caller keeps its
    pre-existing form.
    """
    if sigma is None:
        return residuals
    EPS = 1e-10
    sigma_jax = jnp.asarray(sigma)
    valid_sigma = sigma_jax > EPS
    safe_sigma = jnp.where(valid_sigma, sigma_jax, 1.0)
    return jnp.where(valid_sigma, residuals / safe_sigma, 0.0)


def data_covariance(
    model_fn: Callable[..., Any],
    x: np.ndarray,
    y: np.ndarray,
    params: np.ndarray,
    *,
    n_params_effective: int,
    chunk_size: int,
    loss: str = "linear",
    sigma: np.ndarray | None = None,
    shear_weights: Any = None,
    n_observations: int | None = None,
) -> tuple[np.ndarray, str | None]:
    """Return the Gauss-Newton covariance of the data residual at ``params``.

    Parameters
    ----------
    model_fn : callable
        The whitened model.
    x : np.ndarray
        Grid indices, shape ``(n, 3)``.
    y : np.ndarray
        Whitened data, shape ``(n,)``.
    params : np.ndarray
        Parameter vector of ``model_fn``, shape ``(p,)``.
    n_params_effective : int
        Parameter count of the degrees of freedom, at least ``p``.
    chunk_size : int
        Rows per pass.
    loss : str, optional
        The configured loss. A robust loss scales each row of ``(residual, J)`` by nlsq's rule
        (``robust_scale``) before the factorization and takes ``cost = sum(rho(r**2))``: the
        covariance nlsq reports from the raw residual and Jacobian. ``linear`` leaves them alone.
    sigma : np.ndarray, optional
        One sigma per row for a model that is not whitened (layer 2): the residual is divided by
        it (:func:`sigma_weighted_residuals`, an unusable sigma drops the row). ``None``: ``y``
        and ``model_fn`` already carry the weights.
    shear_weights : array-like, optional
        Per-angle weight table, indexed by ``x[:, 0]``: the residual is multiplied by its square
        root, so the cost is ``sum(rho(w * r**2))`` (layer 2's data term).
    n_observations : int, optional
        Observed rows, for the degrees of freedom; defaults to ``len(y)``.

    Returns
    -------
    covariance : np.ndarray
        ``(p, p)`` matrix ``inv(J.T @ J) * cost / (n - n_params_effective)``; all
        NaN (unknown) if the Jacobian or cost is non-finite, no degree of freedom
        is left, the Jacobian is rank-deficient, the covariance overflows, or a QR or
        inversion fails (``LinAlgError``).
    unknown_reason : str or None
        Which of these made the matrix unknown; ``None`` if it was computed.
    """
    q = jnp.asarray(params, dtype=jnp.float64)

    @jax.jit
    def linearize(q: Any, rows: Any, data: Any, row_sigma: Any, table: Any) -> tuple[Any, Any]:
        def residual(q: Any) -> tuple[Any, Any]:
            r = sigma_weighted_residuals(data - jnp.ravel(model_fn(rows, *q)), row_sigma)
            if table is not None:
                r = r * jnp.sqrt(table[rows[:, 0].astype(jnp.int32)])
            return r, r

        return jax.jacfwd(residual, has_aux=True)(q)

    n = len(y) if n_observations is None else int(n_observations)
    table = None if shear_weights is None else jnp.asarray(shear_weights)
    unknown = np.full((q.size, q.size), np.nan)
    r_factor = np.empty((0, q.size))
    cost = 0.0
    for lo in range(0, len(y), chunk_size):
        chunk = slice(lo, lo + chunk_size)
        jac, residual = linearize(
            q, x[chunk], y[chunk], None if sigma is None else sigma[chunk], table
        )
        jac, residual = np.asarray(jac), np.asarray(residual)
        # rank_deficient_covariance returns None for a non-finite matrix.
        if not np.isfinite(jac).all():
            return unknown, "non-finite Jacobian or cost"
        if loss == "linear":
            cost += float(residual @ residual)
        else:
            _, scaled, chunk_cost = robust_scale(jnp.asarray(residual), jnp.asarray(jac), loss)
            jac, cost = np.asarray(scaled), cost + float(chunk_cost)
            # A finite residual can still overflow robust_scale (r**2 -> inf, 0 * inf = nan).
            if not np.isfinite(jac).all():
                return unknown, "non-finite Jacobian or cost"
        try:
            r_factor = np.linalg.qr(np.vstack([r_factor, jac]), mode="r")
        except np.linalg.LinAlgError as e:
            return unknown, f"factorization failed: {e}"
    if not np.isfinite(cost):
        return unknown, "non-finite Jacobian or cost"
    if n <= n_params_effective:
        return unknown, "too few rows"
    try:
        if rank_deficient_covariance(r_factor, cost=cost / 2, n_data=n, pair=None) is not None:
            return unknown, "rank-deficient Jacobian"
        inverse = np.linalg.inv(r_factor)
    except np.linalg.LinAlgError as e:
        return unknown, f"factorization failed: {e}"
    with np.errstate(over="ignore", invalid="ignore"):
        covariance = inverse @ inverse.T * cost / (n - n_params_effective)
    # A full-rank factor can still have an inverse whose square overflows.
    if not np.isfinite(covariance).all():
        return unknown, "non-finite covariance"
    return covariance, None


def half_cost_gradient(
    model_fn: Callable[..., Any],
    x: np.ndarray,
    y: np.ndarray,
    *,
    chunk_size: int,
    loss: str = "linear",
) -> Callable[[np.ndarray], np.ndarray]:
    """Return the gradient of half of :func:`weighted_cost` (same ``loss``).

    Parameters
    ----------
    model_fn : callable
        The whitened model.
    x : np.ndarray
        Grid indices, shape ``(n, 3)``.
    y : np.ndarray
        Whitened data, shape ``(n,)``.
    chunk_size : int
        Rows per pass.

    Returns
    -------
    callable
        ``gradient(params) -> np.ndarray`` of shape ``(p,)``.
    """

    def half_cost(q: Any, rows: Any, data: Any) -> Any:
        residual = data - jnp.ravel(model_fn(rows, *q))
        if loss == "linear":
            return 0.5 * jnp.sum(residual**2)
        return 0.5 * robust_cost(residual, loss)

    block_gradient = jax.jit(jax.grad(half_cost))

    def gradient(params: np.ndarray) -> np.ndarray:
        q = jnp.asarray(params, dtype=jnp.float64)
        total = np.zeros(q.shape)
        for lo in range(0, len(y), chunk_size):
            total += np.asarray(block_gradient(q, x[lo : lo + chunk_size], y[lo : lo + chunk_size]))
        return total

    return gradient


def streaming_convergence_status(result: Mapping[str, Any]) -> ConvergenceStatus:
    """Return the status of an NLSQ streaming result.

    Parameters
    ----------
    result : mapping
        The optimizer's result; only its top-level ``success`` and
        ``convergence_reason`` are read.

    Returns
    -------
    ConvergenceStatus
        ``"converged"``, ``"max_iter"`` or ``"failed"``.
    """
    if result.get("success"):
        return "converged"
    if result.get("convergence_reason") == "Maximum iterations reached":
        return "max_iter"
    return "failed"
