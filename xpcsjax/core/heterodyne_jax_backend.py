"""JAX-accelerated computational backend for heterodyne correlation.

This module provides JIT-compiled functions for computing the two-component
heterodyne correlation function using the integral formulation (PNAS Eq. S-95).
All functions are designed to be stateless and compatible with JAX
transformations (jit, vmap, grad).

The correlation is computed as
``c2 = offset + contrast × [ref + sample + cross] / f²``,
where transport terms use the integral of the rate J(t):
``half_tr[i,j] = exp(-½q² × |∫ J_rate(t') dt'|)``.

The 14 model parameters in canonical order are
D0_ref, alpha_ref, D_offset_ref,
D0_sample, alpha_sample, D_offset_sample,
v0, beta, v_offset, f0, f1, f2, f3, phi0.
"""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np


def compute_c2_heterodyne(
    params: jnp.ndarray,
    t: jnp.ndarray,
    q: float,
    dt: float,
    phi_angle: float,
    contrast: float = 1.0,
    offset: float = 1.0,
) -> jnp.ndarray:
    """Compute the two-time heterodyne correlation (meshgrid path, JIT-compiled).

    Thin shim around
    :func:`xpcsjax.core.heterodyne_physics_kernel.compute_c2_unified` with
    ``eval_strategy="meshgrid"``. The physics math lives in the unified
    kernel; this function preserves the legacy import path for all NLSQ call
    sites (``compute_residuals``, ``compute_residuals_jacobian``, multi-angle
    stratified fits, etc.) without behavioural change. The kernel evaluates a
    meshgrid over the full per-angle time grid.

    Parameters
    ----------
    params : jnp.ndarray
        Parameter array of shape ``(14,)`` in canonical registry order:
        ``[D0_ref, alpha_ref, D_offset_ref, D0_sample, alpha_sample,
        D_offset_sample, v0, v_beta, v_offset, f0, f1, f2, f3, phi0_het]``.
        The kernel-internal names ``beta`` / ``phi0`` correspond to the
        registry ``v_beta`` / ``phi0_het``.
    t : jnp.ndarray
        Time array, shape ``(N,)``.
    q : float
        Scattering wavevector magnitude.
    dt : float
        Time step.
    phi_angle : float
        Detector phi angle in degrees.
    contrast : float, optional
        Speckle contrast (the kernel-internal ``beta`` of the prefactor),
        default ``1.0``.
    offset : float, optional
        Baseline offset, default ``1.0``.

    Returns
    -------
    jnp.ndarray
        Correlation matrix ``c2``, shape ``(N, N)``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from xpcsjax.core.heterodyne_models import TwoComponentModel
    >>> params = TwoComponentModel().get_default_params()
    >>> t = jnp.arange(8.0) * 0.1
    >>> c2 = compute_c2_heterodyne(params, t, q=0.01, dt=0.1, phi_angle=45.0)
    >>> c2.shape
    (8, 8)
    """
    # Local import to avoid a cycle: physics_kernel.py imports nothing from
    # this module, but importing at module load would chain into JAX init
    # before some downstream test helpers expect it.
    from xpcsjax.core.heterodyne_physics_kernel import compute_c2_unified

    return compute_c2_unified(
        params,
        q,
        dt,
        phi_angle,
        contrast,
        offset,
        eval_strategy="meshgrid",
        t=t,
    )


def compute_c2_heterodyne_pointwise(
    params: jnp.ndarray,
    t: jnp.ndarray,
    q: float,
    dt: float,
    *,
    phi_unique: jnp.ndarray,
    phi_idx: jnp.ndarray,
    t1_idx: jnp.ndarray,
    t2_idx: jnp.ndarray,
    contrast: jnp.ndarray,
    offset: jnp.ndarray,
) -> jnp.ndarray:
    """Pointwise heterodyne correlation at scattered ``(phi, t1, t2)`` triples.

    Thin shim around :func:`xpcsjax.core.heterodyne_physics_kernel.compute_c2_unified`
    with ``eval_strategy="pointwise"``.  Returns a flat ``(P,)`` array —
    one c2 value per point — suitable for feeding NLSQ's
    ``AdaptiveHybridStreamingOptimizer``.

    Physics is IDENTICAL to the meshgrid path: per-t cumulative arrays are
    computed once and then gathered at ``(t1_idx[p], t2_idx[p])`` per point,
    giving exact float-level parity with
    ``compute_c2_heterodyne(params, t, q, dt, phi_unique[phi_idx[p]],
      contrast[phi_idx[p]], offset[phi_idx[p]])[t1_idx[p], t2_idx[p]]``.

    Parameters
    ----------
    params : jnp.ndarray
        Parameter array of shape ``(14,)`` in canonical registry order.
    t : jnp.ndarray
        Time array, shape ``(N,)``.
    q : float
        Scattering wavevector magnitude.
    dt : float
        Time step.
    phi_unique : jnp.ndarray
        Unique phi angles in degrees, shape ``(n_phi,)``.
    phi_idx : jnp.ndarray
        int32 index into ``phi_unique`` per point, shape ``(P,)``.
    t1_idx : jnp.ndarray
        int32 time-1 indices into ``t``, shape ``(P,)``.
    t2_idx : jnp.ndarray
        int32 time-2 indices into ``t``, shape ``(P,)``.
    contrast : jnp.ndarray
        Per-angle speckle contrast, shape ``(n_phi,)``.
    offset : jnp.ndarray
        Per-angle baseline offset, shape ``(n_phi,)``.

    Returns
    -------
    jnp.ndarray
        Flat ``(P,)`` array of ``c2`` values.
    """
    from xpcsjax.core.heterodyne_physics_kernel import compute_c2_unified

    return compute_c2_unified(
        params,
        q,
        dt,
        eval_strategy="pointwise",
        t=t,
        phi_unique=phi_unique,
        phi_idx=phi_idx,
        t1_idx=t1_idx,
        t2_idx=t2_idx,
        contrast_arr=contrast,
        offset_arr=offset,
    )


def compute_residuals(
    params: jnp.ndarray,
    t: jnp.ndarray,
    q: float,
    dt: float,
    phi_angle: float,
    c2_data: jnp.ndarray,
    weights: jnp.ndarray | None = None,
    contrast: float = 1.0,
    offset: float = 1.0,
) -> jnp.ndarray:
    """Compute weighted residuals between model and data.

    Parameters
    ----------
    params : jnp.ndarray
        Parameter array, shape ``(14,)``.
    t : jnp.ndarray
        Time array.
    q : float
        Scattering wavevector magnitude.
    dt : float
        Time step.
    phi_angle : float
        Detector phi angle in degrees.
    c2_data : jnp.ndarray
        Experimental correlation data.
    weights : jnp.ndarray, optional
        Weights (``1 / uncertainty**2``). Defaults to ones when ``None``.
    contrast : float, optional
        Speckle contrast (the kernel-internal ``beta``), default ``1.0``.
    offset : float, optional
        Baseline offset, default ``1.0``.

    Returns
    -------
    jnp.ndarray
        Flattened residual array (off-diagonal, frame-0-excluded support).
    """
    if weights is None:
        weights = jnp.ones_like(c2_data)
    return _compute_residuals_jit(  # type: ignore[no-any-return]
        params, t, q, dt, phi_angle, c2_data, weights, contrast, offset
    )


def _sqrt_mask_weights(weights: jnp.ndarray) -> jnp.ndarray:
    """``sqrt(weight)`` with a non-positive or non-finite weight masked to 0.

    A masked pixel keeps its residual row (always 0) but is not an observation, the
    same convention as the stratified engine (sigma = inf) and ``n_contributing_rows``.
    """
    return jnp.sqrt(jnp.where(jnp.isfinite(weights) & (weights > 0), weights, 0.0))


def _weighted_residuals(
    c2_model: jnp.ndarray, c2_data: jnp.ndarray, weights: jnp.ndarray
) -> jnp.ndarray:
    """``(model - data) * sqrt(weight)`` with a masked pixel's residual exactly 0.

    The difference is zeroed before the multiply so a NaN/inf datum under a masked weight
    cannot produce ``NaN * 0``. Identical to the plain product for valid pixels.
    """
    valid = jnp.isfinite(weights) & (weights > 0)
    return jnp.where(valid, c2_model - c2_data, 0.0) * _sqrt_mask_weights(weights)


@lru_cache(maxsize=64)
def _offdiag_indices(n_time: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the static off-diagonal gather indices for an ``n_time × n_time`` grid.

    The chi-square support excludes the t=0 row/column and the ``t1==t2``
    diagonal, leaving ``(n_time-1) * (n_time-2)`` pairs where both row > 0 and
    col > 0. This set depends only on ``n_time`` (a concrete int at trace time),
    so it is computed once host-side with NumPy and memoized — avoiding the
    per-evaluation ``jnp.eye`` + ``jnp.nonzero`` (~30x slower) that XLA does not
    constant-fold (constant folding is disabled package-wide).

    The arrays are returned as plain NumPy (not ``jnp.asarray``): JAX accepts
    NumPy integer index arrays in ``residuals[rows, cols]`` and bakes them in as
    trace constants. Materializing ``jnp`` arrays here would, on a first call
    made *inside* a trace, capture that trace into the memoized value and leak it
    across subsequent traces (UnexpectedTracerError under vmap).
    """
    indices = np.arange(n_time)
    boundary_mask = (indices[:, None] > 0) & (indices[None, :] > 0)
    valid_mask = boundary_mask & ~np.eye(n_time, dtype=bool)
    rows, cols = np.nonzero(valid_mask)
    return rows, cols


@jax.jit
def _compute_residuals_jit(
    params: jnp.ndarray,
    t: jnp.ndarray,
    q: float,
    dt: float,
    phi_angle: float,
    c2_data: jnp.ndarray,
    weights: jnp.ndarray,
    contrast: float,
    offset: float,
) -> jnp.ndarray:
    """JIT-compiled residuals computation (always receives weights).

    Two boundary exclusions are applied at residual construction (upstream
    ``heterodyne._compute_residuals_jit`` parity):

    1. The t=0 row ``(0, j)`` and t=0 column ``(i, 0)`` are excluded. The
       first frame holds the correlator's raw output; the experimental
       boundary is not used in chi-square fitting.
    2. The diagonal ``t1==t2`` is excluded (homodyne parity): corrected
       diagonal values are interpolated estimates, not real physics.

    The returned vector has shape ``(n_time-1) * (n_time-2)`` — only
    off-diagonal pairs where both row > 0 and col > 0.
    """
    c2_model = compute_c2_heterodyne(params, t, q, dt, phi_angle, contrast, offset)
    residuals = _weighted_residuals(c2_model, c2_data, weights)
    rows, cols = _offdiag_indices(c2_data.shape[0])
    return residuals[rows, cols]  # type: ignore[no-any-return]


@jax.jit
def compute_chi_squared(
    params: jnp.ndarray,
    t: jnp.ndarray,
    q: float,
    dt: float,
    phi_angle: float,
    c2_data: jnp.ndarray,
    weights: jnp.ndarray,
    contrast: float,
    offset: float,
) -> jnp.ndarray:
    """Compute chi-squared (JIT-compiled).

    Evaluates ``chi2 = sum((c2_model - c2_data)**2 * weights)`` over the same
    off-diagonal, frame-0-excluded support ``_compute_residuals_jit`` uses for
    the real NLSQ fit — the t=0 row/column and the ``t1==t2`` diagonal are not
    physically meaningful data and were previously included here despite
    being excluded from the residual path.

    Parameters
    ----------
    params : jnp.ndarray
        Parameter array, shape ``(14,)``.
    t : jnp.ndarray
        Time array.
    q : float
        Scattering wavevector magnitude.
    dt : float
        Time step.
    phi_angle : float
        Detector phi angle in degrees.
    c2_data : jnp.ndarray
        Experimental correlation data.
    weights : jnp.ndarray
        Weights (``1 / uncertainty**2``).
    contrast : float
        Speckle contrast.
    offset : float
        Baseline offset.

    Returns
    -------
    jnp.ndarray
        Chi-squared scalar.
    """
    c2_model = compute_c2_heterodyne(params, t, q, dt, phi_angle, contrast, offset)
    rows, cols = _offdiag_indices(c2_data.shape[0])
    diff = c2_model[rows, cols] - c2_data[rows, cols]
    w = weights[rows, cols]
    # Same masking as _sqrt_mask_weights: a non-positive/non-finite weight is not an observation.
    valid = jnp.isfinite(w) & (w > 0)
    w = jnp.where(valid, w, 0.0)
    # Mask before squaring: a huge value under a zero weight would overflow to inf and 0*inf = NaN.
    diff = jnp.where(valid, diff, 0.0)
    return jnp.sum(diff**2 * w)


@jax.jit
def compute_multi_angle_residuals(
    params: jnp.ndarray,
    t: jnp.ndarray,
    q: float,
    dt: float,
    phi_angles: jnp.ndarray,
    c2_data_batch: jnp.ndarray,
    weights_batch: jnp.ndarray,
    contrasts: jnp.ndarray,
    offsets: jnp.ndarray,
) -> jnp.ndarray:
    """Compute residuals for multiple phi angles simultaneously (JIT-compiled).

    Parameters
    ----------
    params : jnp.ndarray
        Parameter array, shape ``(14,)``.
    t : jnp.ndarray
        Time array, shape ``(N,)``.
    q : float
        Scattering wavevector magnitude.
    dt : float
        Time step.
    phi_angles : jnp.ndarray
        Phi angles in degrees, shape ``(n_phi,)``.
    c2_data_batch : jnp.ndarray
        Experimental data, shape ``(n_phi, N, N)``.
    weights_batch : jnp.ndarray
        Weights, shape ``(n_phi, N, N)``.
    contrasts : jnp.ndarray
        Per-angle contrasts, shape ``(n_phi,)``.
    offsets : jnp.ndarray
        Per-angle offsets, shape ``(n_phi,)``.

    Returns
    -------
    jnp.ndarray
        Stacked flattened residuals, shape ``(n_phi * (N-1) * (N-2),)``.
    """

    def single_angle_residual(
        phi: jnp.ndarray,
        c2_exp: jnp.ndarray,
        w: jnp.ndarray,
        c: jnp.ndarray,
        o: jnp.ndarray,
    ) -> jnp.ndarray:
        # Match _compute_residuals_jit / upstream: exclude BOTH the t=0
        # boundary row/col and the diagonal before flattening, so joint
        # multi-phi fits use the same chi-square support as single-phi fits.
        c2_model = compute_c2_heterodyne(params, t, q, dt, phi, c, o)
        residuals = _weighted_residuals(c2_model, c2_exp, w)
        rows, cols = _offdiag_indices(c2_exp.shape[0])
        return residuals[rows, cols]  # type: ignore[no-any-return]

    compute_all = jax.vmap(single_angle_residual, in_axes=(0, 0, 0, 0, 0))
    residuals_batch = compute_all(phi_angles, c2_data_batch, weights_batch, contrasts, offsets)
    return residuals_batch.ravel()
