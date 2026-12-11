"""Shared covariance post-processing for the NLSQ result paths.

The solver-side covariance (nlsq ``curve_fit`` pcov) is ``s² · (JᵀJ)⁻¹`` with
``s² = cost / (ysize − n_params)`` where ``ysize`` is the length of the residual
VECTOR the solver saw. On the stratification engine
(:class:`~xpcsjax.optimization.nlsq.strategies.residual_jit.StratifiedResidualFunctionJIT`)
that vector carries chunk padding and the zero-masked ``t1 == t2`` rows, none
of which are observations, so ``ysize`` over-counts the degrees of freedom and
the reported uncertainties are too small by ``sqrt((n_valid − p) / (ysize − p))``.
:func:`rescale_covariance_dof` undoes exactly that factor after the solve, so
the solve itself (and every rtol-gated parity baseline on it) is untouched.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np


def _inverse_normal_matrix(matrix: np.ndarray, count: int) -> np.ndarray | None:
    """Invert ``JᵀJ`` accumulated over ``count`` rows, or None if it is rank-deficient.

    The rank is judged on the unit-diagonal matrix, because parameter units
    differ by many orders of magnitude.
    """
    n = matrix.shape[0]
    col_scale = np.sqrt(np.abs(np.diag(matrix)))
    col_scale[col_scale == 0.0] = 1.0
    unit = matrix / np.outer(col_scale, col_scale)
    if not np.all(np.isfinite(unit)):
        return None
    eigenvalues = np.linalg.eigvalsh(unit)
    # Round-off in an exactly dependent matrix stays near eps. The margin grows
    # as sqrt(count), the usual growth of summation error; a limit growing as
    # count would reject well-identified fits on very large datasets.
    # shortcut: JᵀJ resolves less than J does; use a blockwise QR of J if a fit
    # ever needs more.
    cutoff = np.finfo(np.float64).eps * np.sqrt(max(count, 1)) * n * eigenvalues[-1]
    if not eigenvalues[0] > cutoff:
        return None
    return np.linalg.inv(unit) / np.outer(col_scale, col_scale)


def hessian_covariance(hessian: np.ndarray, s2: float, count: int) -> np.ndarray | None:
    """Covariance ``2 * s2 * inverse(hessian)`` of a loss Hessian, or None if unusable.

    None means the Hessian is not finite or fails the rank check of
    :func:`_inverse_normal_matrix` over ``count`` rows (not positive-definite or
    numerically rank-deficient), the eigenvalue or inversion routine fails, or
    the inverse is not finite. There is no pseudo-inverse.
    """
    hessian = np.asarray(hessian, dtype=np.float64)
    if not np.all(np.isfinite(hessian)):
        return None
    try:
        inverse = _inverse_normal_matrix(0.5 * (hessian + hessian.T), count)
    except np.linalg.LinAlgError:
        return None
    if inverse is None:
        return None
    covariance = 2.0 * s2 * inverse
    return covariance if np.all(np.isfinite(covariance)) else None


def rescale_covariance_dof(
    pcov: np.ndarray,
    *,
    n_rows_solver: int,
    n_valid: int,
    n_params: int,
) -> np.ndarray:
    """Re-express a solver covariance on the valid-observation dof.

    Parameters
    ----------
    pcov : np.ndarray
        Solver covariance, already scaled by ``cost / (n_rows_solver − n_params)``.
    n_rows_solver : int
        Length of the residual vector the solver scaled ``pcov`` with
        (padding and masked rows included).
    n_valid : int
        Number of genuine observations in that vector.
    n_params : int
        Optimizer parameter count used in the solver's dof.

    Returns
    -------
    np.ndarray
        ``pcov · (n_rows_solver − n_params) / (n_valid − n_params)``. Returned
        unchanged when the counts agree or when either dof is non-positive
        (the solver already reports an all-``inf`` covariance for that case).
    """
    pcov = np.asarray(pcov, dtype=np.float64)
    dof_solver = int(n_rows_solver) - int(n_params)
    dof_valid = int(n_valid) - int(n_params)
    if dof_solver == dof_valid or dof_solver <= 0 or dof_valid <= 0:
        return pcov
    return pcov * (dof_solver / dof_valid)


def finalize_covariance(
    pcov: np.ndarray | None, n_params: int, held: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Turn a solver covariance into ``(covariance, uncertainties, is_placeholder)``.

    One rule for every path: a covariance is REAL only when every entry is
    finite and every variance is strictly positive. Anything else — the
    solver's all-``inf`` singular marker, a pseudo-inverse whose null-space
    directions read as exactly ``0.0`` variance ("infinite precision"), a
    negative diagonal from a non-PD Hessian, or no covariance at all — is
    reported as all-``NaN`` with ``is_placeholder=True`` so it can never be
    mistaken for a measured uncertainty.

    ``held`` marks parameters held by equal bounds. They are not estimated, so their
    covariance row and column are structural zeros: the rule is applied to the free
    block and the zeros are put back, whether or not the free block is measured.
    """
    if held is not None and np.any(held):
        held = np.asarray(held, dtype=bool)
        free = ~held
        block = None
        if pcov is not None and np.shape(pcov) == (n_params, n_params):
            block = np.asarray(pcov, dtype=np.float64)[np.ix_(free, free)]
        cov_free, unc_free, placeholder = finalize_covariance(block, int(free.sum()))
        cov = np.zeros((n_params, n_params), dtype=np.float64)
        unc = np.zeros(n_params, dtype=np.float64)
        cov[np.ix_(free, free)] = cov_free
        unc[free] = unc_free
        return cov, unc, placeholder
    nan_cov = np.full((n_params, n_params), np.nan, dtype=np.float64)
    nan_unc = np.full(n_params, np.nan, dtype=np.float64)
    if pcov is None:
        return nan_cov, nan_unc, True
    pcov = np.asarray(pcov, dtype=np.float64)
    if pcov.shape != (n_params, n_params):
        return nan_cov, nan_unc, True
    # A parameter whose whole row and column are NaN is unknown (see
    # rank_deficient_covariance); the others are judged by the rule above.
    nan_axis = np.isnan(pcov)
    unknown = nan_axis.all(axis=0) & nan_axis.all(axis=1)
    if unknown.any():
        if unknown.all():
            return nan_cov, nan_unc, True
        known = ~unknown
        cov_known, unc_known, placeholder = finalize_covariance(
            pcov[np.ix_(known, known)], int(known.sum())
        )
        if placeholder:
            return nan_cov, nan_unc, True
        nan_cov[np.ix_(known, known)] = cov_known
        nan_unc[known] = unc_known
        return nan_cov, nan_unc, False
    diag = np.diag(pcov)
    if not (np.all(np.isfinite(pcov)) and np.all(diag > 0.0)):
        return nan_cov, nan_unc, True
    return pcov, np.sqrt(diag), False


_EPS = float(np.finfo(np.float64).eps)

# A parameter is estimable when the Jacobian's null space holds less than this share of
# its unit coordinate direction; its pseudo-inverse variance is then exact.
_ESTIMABLE_SHARE = 1e-12
# Column norms that differ by more than this / eps hide a parameter's coupling to the null
# space at round-off level (coupling ~ eps * spread), so no parameter is called estimable.
_SPREAD_TOL = 1e-7

# The dependent column must be a multiple of its partner this closely (unit-norm
# columns); the heterodyne chain rule gives about 10 eps.
_PAIR_RESIDUAL_TOL = 1e-12
# Least round-off allowed on each unit-norm column coefficient.
_COEF_ROUNDOFF = 4.0 * _EPS
# Largest change, in units of sd_i * sd_j, that coefficients hidden within
# round-off may make to the covariance of the identifiable parameters.
_HIDDEN_COEF_TOL = 1e-2


def null_space_parameters(
    J: np.ndarray | None, names: list[str], n_data: int, *, share: float = _ESTIMABLE_SHARE
) -> list[str]:
    """Names of the parameters that take part in the Jacobian's null space.

    Uses the rank cutoff of :func:`rank_deficient_covariance` on the unit-norm
    columns. A parameter is named when the null space holds at least ``share`` of
    its (unit) coordinate direction, i.e. ``sum_k v_k[i]² >= share`` over the null
    right singular vectors, which does not depend on how the null basis is rotated.

    Parameters
    ----------
    J : np.ndarray or None
        Solver Jacobian at the solution, shape ``(m, len(names))``.
    names : list of str
        Parameter names, one per column of ``J``.
    n_data : int
        Number of observations (enters the rank cutoff).
    share : float, optional
        Smallest null-space share of a parameter's direction that names it.

    Returns
    -------
    list of str
        Names in column order; empty when ``J`` is full rank or unusable.
    """
    if J is None:
        return []
    J = np.asarray(J, dtype=np.float64)
    if J.ndim != 2 or not (len(names) == J.shape[1] <= J.shape[0]) or not np.all(np.isfinite(J)):
        return []
    norm = np.linalg.norm(J, axis=0)
    norm[norm == 0.0] = 1.0
    # RᵀR = JᵀJ: the (p, p) factor has the same right singular vectors as J
    R = np.empty((0, J.shape[1]))
    for start in range(0, J.shape[0], _QR_BLOCK_ROWS):  # no second copy of a big J
        R = np.linalg.qr(np.vstack([R, J[start : start + _QR_BLOCK_ROWS] / norm]), mode="r")
    _, s, vt = np.linalg.svd(R)
    null = vt[s <= _EPS * max(n_data, J.shape[1]) * s[0]]
    if not null.size:
        return []
    if _EPS * norm.max() / norm.min() > _SPREAD_TOL:
        return list(names)  # no coupling can be ruled out (see _SPREAD_TOL)
    weight = np.sum(null**2, axis=0)
    return [name for name, w in zip(names, weight, strict=True) if w >= share]


def _estimable_covariance(
    Q: np.ndarray, norm: np.ndarray, cutoff: float, cost: float, n_data: int
) -> np.ndarray:
    """``pinv(JᵀJ) · 2·cost / (n − p)`` for the estimable parameters, NaN elsewhere.

    ``Q = J / norm`` has unit-norm columns. A parameter whose coordinate axis is
    orthogonal to the null space is determined by the data whatever the null
    directions do, so its variance and its covariances with the other estimable
    parameters do not depend on which generalised inverse is taken. The others get
    a NaN row and column: their pseudo-inverse values are minimum-norm artefacts.
    All-NaN when no parameter is estimable.
    """
    p = Q.shape[1]
    covariance = np.full((p, p), np.nan)
    if _EPS * norm.max() / norm.min() > _SPREAD_TOL:
        return covariance
    _, s, vt = np.linalg.svd(Q)
    kept = s > cutoff
    estimable = np.sum(vt[~kept] ** 2, axis=0) < _ESTIMABLE_SHARE
    if not estimable.any() or not kept.any():
        return covariance
    factor = (vt[kept].T / s[kept]) / norm[:, None]
    scale = 2.0 * cost / (n_data - p)
    covariance[np.ix_(estimable, estimable)] = (factor @ factor.T)[
        np.ix_(estimable, estimable)
    ] * scale
    return covariance


def rank_deficient_covariance(
    J: np.ndarray | None,
    *,
    cost: float | None,
    n_data: int,
    pair: tuple[int, int] | None,
) -> np.ndarray | None:
    """Covariance ``pinv(JᵀJ) · 2·cost / (n − p)`` of a rank-deficient fit.

    nlsq >= 0.8 reports all-``inf`` when the pseudo-inverse it builds from a
    rank-deficient Jacobian fails its accuracy checks, which discards the
    identifiable parameters' uncertainties too; when it accepts, the degenerate
    parameters' entries can still be wrong. Only one degeneracy is reported with
    numbers: the one the model is known to have. Its Moore-Penrose inverse is
    built from the other columns, and is used only if coefficients hidden within
    round-off would leave the other parameters' entries unchanged.

    Parameters
    ----------
    J : np.ndarray or None
        Solver Jacobian at the solution, shape ``(m, p)``, robust-loss scaled.
        Zero padding rows are harmless.
    cost : float or None
        Solver cost (``0.5 · Σρ``).
    n_data : int
        Number of observations (``n`` above and in the rank cutoff).
    pair : tuple of int or None
        Columns ``(partner, dependent)`` the model makes proportional
        (``f0``, ``f2``), or None when the two are not both free.

    Returns
    -------
    np.ndarray or None
        None when ``J`` is not rank-deficient or the inputs are unusable (keep
        the solver covariance). Otherwise a ``(p, p)`` matrix: the pseudo-inverse
        when ``pair`` is the only dependency, whose two entries are minimum-norm
        values and not individually meaningful. In every other case the estimable
        parameters (see :func:`_estimable_covariance`) keep their entries and the
        rest get a NaN row and column.
    """
    if J is None or cost is None or not (np.isfinite(cost) and cost >= 0):
        return None
    J = np.asarray(J, dtype=np.float64)
    if J.ndim != 2 or not (J.shape[0] and 0 < J.shape[1] < n_data) or not np.all(np.isfinite(J)):
        return None
    p = J.shape[1]
    R = np.linalg.qr(J, mode="r")  # RᵀR = JᵀJ, so everything below is (p, p)
    norm = np.linalg.norm(R, axis=0)
    norm[norm == 0.0] = 1.0
    Q = R / norm
    s = np.linalg.svd(Q, compute_uv=False)
    cutoff = _EPS * max(n_data, p) * s[0]
    rank = int(np.sum(s > cutoff))
    if rank == p:
        return None
    unknown = _estimable_covariance(Q, norm, cutoff, float(cost), n_data)
    if pair is None or rank != p - 1:
        return unknown

    partner, dependent = pair
    keep = np.delete(np.arange(p), dependent)
    u, s_keep, vt = np.linalg.svd(Q[:, keep], full_matrices=False)
    ratio = Q[:, partner] @ Q[:, dependent]
    residual = np.linalg.norm(Q[:, dependent] - ratio * Q[:, partner])
    if np.sum(s_keep > cutoff) < p - 1 or residual > _PAIR_RESIDUAL_TOL:
        return unknown

    pinv_keep = (vt.T / s_keep) @ u.T
    inverse = (vt.T / s_keep) / norm[keep, None]

    def pseudo_inverse(coef: np.ndarray) -> np.ndarray:
        """``pinv(JᵀJ)`` if column ``dependent`` is ``Q[:, keep] @ coef``."""
        null = np.zeros(p)
        null[dependent] = 1.0
        null[keep] = -coef * norm[dependent] / norm[keep]
        null /= np.linalg.norm(null)
        factor = -np.outer(null, null[keep] @ inverse)
        factor[keep] += inverse
        return factor @ factor.T

    pcov = pseudo_inverse(np.where(keep == partner, ratio, 0.0))
    coef = pinv_keep @ Q[:, dependent]
    gain = np.linalg.norm(pinv_keep, axis=1)  # coefficient error per unit column error
    # A coefficient can hide in whatever the pair actually disagrees by.
    allowance = max(_COEF_ROUNDOFF, 4.0 * residual) * gain
    hidden = pseudo_inverse(coef + np.copysign(allowance, coef))
    # The pair's own entries carry no meaning, so only the others are compared.
    rest = np.ix_(*[np.delete(np.arange(p), [partner, dependent])] * 2)
    sd = np.sqrt(np.diag(pcov))
    if not np.all(np.abs(hidden - pcov)[rest] <= _HIDDEN_COEF_TOL * np.outer(sd, sd)[rest]):
        return unknown
    return pcov * (2.0 * float(cost) / (n_data - p))


def _rho(loss: str, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(rho, rho', rho'')`` of the scipy/nlsq robust losses at ``z = (f/f_scale)²``."""
    if loss == "linear":
        return z, np.ones_like(z), np.zeros_like(z)
    if loss == "huber":
        big = z > 1.0
        tail = np.where(big, z, 1.0)  # both np.where branches are evaluated
        rho0 = np.where(big, 2.0 * np.sqrt(tail) - 1.0, z)
        rho1 = tail**-0.5
        rho2 = np.where(big, -0.5 * tail**-1.5, 0.0)
        return rho0, rho1, rho2
    if loss == "soft_l1":
        t = 1.0 + z
        return 2.0 * (np.sqrt(t) - 1.0), t**-0.5, -0.5 * t**-1.5
    if loss == "cauchy":
        return np.log1p(z), 1.0 / (1.0 + z), -1.0 / (1.0 + z) ** 2
    if loss == "arctan":
        return np.arctan(z), 1.0 / (1.0 + z**2), -2.0 * z / (1.0 + z**2) ** 2
    raise ValueError(f"unknown robust loss {loss!r}")


def robust_scale_residual_jacobian(
    f: np.ndarray, J: np.ndarray, *, loss: str = "linear", f_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray, float]:
    """Mirror nlsq/scipy ``scale_for_robust_loss_function`` on the host.

    Returns ``(f_scaled, J_scaled, cost)`` where ``cost = Σ ρ`` (nlsq's
    ``2 * res.cost``), so ``cost / (n − p) · (J_scaledᵀ J_scaled)⁻¹`` is the
    SAME estimator nlsq's ``curve_fit`` reports for a solve run with ``loss``.
    For ``loss="linear"`` this is the identity and ``cost`` is the plain SSR.
    """
    f = np.asarray(f, dtype=np.float64)
    J = np.asarray(J, dtype=np.float64)
    if loss == "linear":
        return f, J, float(np.sum(f * f))
    z = (f / f_scale) ** 2
    rho0, rho1, rho2 = _rho(loss, z)
    rho0 = rho0 * f_scale**2
    rho2 = rho2 / f_scale**2
    j_scale = rho1 + 2.0 * rho2 * f * f
    j_scale = np.sqrt(np.where(j_scale < _EPS, _EPS, j_scale))
    return f * rho1 / j_scale, J * j_scale[:, None], float(np.sum(rho0))


# Row block for the R factor, so the rank check adds no second copy of J.
_QR_BLOCK_ROWS = 100_000


def gauss_newton_covariance(
    f: np.ndarray,
    J: np.ndarray,
    *,
    n_valid: int,
    n_params: int,
    loss: str = "linear",
    f_scale: float = 1.0,
    check_rank: bool = False,
    pair: tuple[int, int] | None = None,
) -> np.ndarray:
    """Strict ``s² (JᵀJ)⁻¹`` on the same robust-loss convention as the solver.

    ``s² = cost / max(n_valid − n_params, 1)``. A singular ``JᵀJ`` raises
    ``numpy.linalg.LinAlgError`` and a non-finite or non-positive-diagonal
    result raises ``ValueError`` — callers map both to
    :func:`finalize_covariance`'s all-``NaN`` placeholder. With ``check_rank``
    a rank-deficient ``J`` goes to :func:`rank_deficient_covariance` with
    ``pair``: its pseudo-inverse when ``pair`` is the only dependency, otherwise
    the estimable parameters' entries with NaN for the rest (``ValueError`` when
    none is estimable). Without it no pseudo-inverse is used.
    """
    _, J_s, cost = robust_scale_residual_jacobian(f, J, loss=loss, f_scale=f_scale)
    pcov = None
    if check_rank:
        R = np.empty((0, J_s.shape[1]))
        for start in range(0, J_s.shape[0], _QR_BLOCK_ROWS):
            R = np.linalg.qr(np.vstack([R, J_s[start : start + _QR_BLOCK_ROWS]]), mode="r")
        pcov = rank_deficient_covariance(R, cost=cost / 2, n_data=int(n_valid), pair=pair)
    if pcov is None:
        s2 = cost / max(int(n_valid) - int(n_params), 1)
        JTJ = J_s.T @ J_s
        del J_s
        pcov = np.linalg.inv(JTJ) * s2
    _, _, placeholder = finalize_covariance(pcov, pcov.shape[0])
    if placeholder:
        raise ValueError("covariance non-finite or non-positive diagonal at popt")
    return pcov


# Column-block width for the host covariance Jacobian (see
# _chunked_jacfwd_dense). n_params is small (16 for two_component); 4 blocks
# of 4 tangents cap the forward-AD tangent width at 4 instead of n_params
# while staying byte-identical.
_COV_JACFWD_COL_BLOCK = 4


def _chunked_jacfwd_dense(
    fn: Callable[[np.ndarray], jnp.ndarray],
    x: np.ndarray,
    *,
    col_block: int = _COV_JACFWD_COL_BLOCK,
) -> np.ndarray:
    """Column-blocked forward-mode Jacobian, numerically identical to ``jax.jacfwd``.

    ``jax.jacfwd(fn)(x)`` builds the full ``(n_out, n_in)`` Jacobian by pushing
    all ``n_in`` basis tangents through ``fn`` at once, so every intermediate of
    ``fn`` is materialised at width ``n_in``. For the heterodyne stratified-LS
    covariance ``n_out`` is the full support (~23M points) and ``n_in`` is the
    16-ish joint parameters, so that ``n_in``-wide tangent is the dominant
    transient -- the ~3 GB+ spike that drives the post-solve memory peak.

    Computing the columns in small blocks (each a ``vmap``'d JVP over ``col_block``
    basis vectors, moved to host and released before the next block) yields the
    SAME columns -- ``jvp`` is exact and column order is preserved -- while capping
    the live tangent width at ``col_block``. The assembled ``J`` (and therefore
    ``JᵀJ`` and the covariance) is byte-identical to ``jax.jacfwd`` up to XLA
    fusion noise (<= ULP); this only affects the post-solve covariance, never the
    fit trajectory.

    Also used by ``strategies/stratified_ls.py``'s (>=1 M point) post-solve
    Jacobian, which had the same full-width ``jax.jacfwd`` memory spike as the
    heterodyne stratified-LS path this was first written for.

    Parameters
    ----------
    fn : callable
        ``params (n_in,) -> residuals (n_out,)`` (the joint residual). May be
        ``jax.jit``-wrapped.
    x : np.ndarray
        Point at which to evaluate the Jacobian (the converged ``popt``).
    col_block : int, optional
        Number of parameter columns evaluated per block. Defaults to
        :data:`_COV_JACFWD_COL_BLOCK`.

    Returns
    -------
    np.ndarray, (n_out, n_in) float64
        The dense Jacobian, matching ``np.asarray(jax.jacfwd(fn)(x))``.
    """
    x_jax = jnp.asarray(x, dtype=jnp.float64)
    n_in = int(x_jax.shape[0])
    eye = jnp.eye(n_in, dtype=x_jax.dtype)

    def _jvp_col(tangent: jnp.ndarray) -> jnp.ndarray:
        # jvp(fn, primal, e_j)[1] == d fn / d x_j == column j of the Jacobian.
        return jax.jvp(fn, (x_jax,), (tangent,))[1]

    jt: np.ndarray | None = None  # (n_in, n_out), filled block by block
    for c0 in range(0, n_in, max(1, col_block)):
        tangents = eye[c0 : c0 + max(1, col_block)]  # (b, n_in)
        # (b, n_out): row r is column (c0 + r) of J. Pull to host and let the
        # device buffer for this block free before the next block allocates.
        block_cols = np.asarray(jax.vmap(_jvp_col)(tangents), dtype=np.float64)
        if jt is None:
            # Preallocate once (no concatenate copy): at >=1 M points x tens of
            # params the dense J is several GB, so a second copy is the peak.
            jt = np.empty((n_in, block_cols.shape[1]), dtype=np.float64)
        jt[c0 : c0 + block_cols.shape[0]] = block_cols

    if jt is None:  # n_in == 0
        return np.empty((0, 0), dtype=np.float64)
    # (n_in, n_out) -> (n_out, n_in) as a view.
    return jt.T
