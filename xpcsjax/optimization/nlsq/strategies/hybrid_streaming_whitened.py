"""Chunked data passes for whitened laminar streaming fits.

xpcsjax divides data and model by sigma itself, so the solver sees an
unweighted problem. Rows are ``(phi_idx, t1_idx, t2_idx)`` grid indices.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np

from xpcsjax.optimization.exceptions import NLSQNoObservationsError
from xpcsjax.optimization.nlsq.data_prep import sigma_in_sorted_phi_order

# A row with sigma at or below this floor is not observed.
_SIGMA_FLOOR = 1e-10


def full_sigma_grid(sigma: Any, phi_raw: Any, *, n_phi: int, n_t: int) -> np.ndarray | None:
    """Return sigma on the ``(n_phi, n_t, n_t)`` grid in sorted-angle order.

    Parameters
    ----------
    sigma : array_like or None
        A grid with one slab per angle in the order of ``phi_raw``, or a single
        ``(n_t, n_t)`` or ``(1, n_t, n_t)`` slab shared by all angles.
    phi_raw : array_like or None
        Angles in the order of the sigma slabs.
    n_phi : int
        Number of angles.
    n_t : int
        Number of times.

    Returns
    -------
    np.ndarray or None
        The grid, possibly a read-only view; ``None`` if ``sigma`` is ``None``.

    Raises
    ------
    ValueError
        If sigma does not fit the grid.
    """
    if sigma is None:
        return None
    grid = np.asarray(sigma, dtype=np.float64)
    shape = (n_phi, n_t, n_t)
    if grid.shape in ((n_t, n_t), (1, n_t, n_t)):
        return np.broadcast_to(grid, shape)
    if grid.ndim == 3:
        grid = sigma_in_sorted_phi_order(grid, phi_raw)
    if grid.shape != shape:
        raise ValueError(f"sigma has shape {grid.shape}, which does not fit the {shape} grid")
    return grid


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
        Integer grid indices, shape ``(n, 3)``.
    y_data : np.ndarray
        Data values, shape ``(n,)``.
    sigma_grid : np.ndarray or None
        A :func:`full_sigma_grid` result; ``None`` means unit weights.
    chunk_size : int
        Rows per pass.

    Returns
    -------
    x_kept : np.ndarray
        Indices of the observed rows.
    y_kept : np.ndarray
        Their data divided by sigma.
    inv_sigma : np.ndarray or None
        ``1 / sigma`` on the grid, zero at or below the floor.

    Raises
    ------
    NLSQNoObservationsError
        If no row is observed.
    """
    inv_sigma = None
    if sigma_grid is not None:
        inv_sigma = np.divide(
            1.0, sigma_grid, out=np.zeros(sigma_grid.shape), where=sigma_grid > _SIGMA_FLOOR
        )
        x_parts, y_parts = [x_data[:0]], [y_data[:0]]
        for lo in range(0, len(y_data), chunk_size):
            x = x_data[lo : lo + chunk_size]
            cells = x[:, 0], x[:, 1], x[:, 2]
            keep = sigma_grid[cells] > _SIGMA_FLOOR
            x_parts.append(x[keep])
            y_parts.append(y_data[lo : lo + chunk_size][keep] * inv_sigma[cells][keep])
        x_data, y_data = np.concatenate(x_parts), np.concatenate(y_parts)
    if len(y_data) == 0:
        raise NLSQNoObservationsError(
            "no observations: no off-diagonal row has sigma above the floor",
            {"sigma_floor": _SIGMA_FLOOR},
        )
    return x_data, y_data, inv_sigma


def whiten_model(model_fn: Callable[..., Any], inv_sigma: np.ndarray | None) -> Callable[..., Any]:
    """Return the model divided by sigma.

    Parameters
    ----------
    model_fn : callable
        ``model_fn(x_batch, *params)``.
    inv_sigma : np.ndarray or None
        The grid from :func:`whiten_observations`.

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
        cells = tuple(x_batch[..., i].astype(jnp.int32) for i in range(3))
        return model * weights[cells].reshape(jnp.shape(model))

    return weighted_model


def weighted_cost(
    model_fn: Callable[..., Any],
    x: np.ndarray,
    y: np.ndarray,
    params: np.ndarray,
    *,
    chunk_size: int,
) -> float:
    """Return the sum of squared residuals of already whitened data and model.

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

    Returns
    -------
    float
        Sum of squared residuals.
    """
    cost = 0.0
    for lo in range(0, len(y), chunk_size):
        model = np.ravel(model_fn(x[lo : lo + chunk_size], *params))
        residual = y[lo : lo + chunk_size] - model
        cost += float(residual @ residual)
    return cost


def averaged_scaling_start(
    model_fn: Callable[..., Any],
    x: np.ndarray,
    y: np.ndarray,
    params: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray] | None,
    *,
    chunk_size: int,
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

    Returns
    -------
    start : np.ndarray
        A copy of ``params``, with the clipped least-squares pair if it is kept.
    used : bool
        Whether the pair was kept: its columns are independent and it costs
        strictly less than the pair in ``params``.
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
    # R[2, 2]**2 is part of every pair's cost, so it is left out of the comparison.
    if not np.sum((a @ pair[::-1] - b) ** 2) < np.sum((a @ start[1::-1] - b) ** 2):
        return start, False
    start[:2] = pair
    return start, True
