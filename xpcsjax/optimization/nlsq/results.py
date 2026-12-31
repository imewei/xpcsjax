"""NLSQ optimization result classes.

This module extracts result dataclasses from nlsq_wrapper.py
to reduce file size and improve maintainability.

Extracted from nlsq_wrapper.py as part of technical debt remediation (Dec 2025).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from xpcsjax.utils.logging import get_logger

if TYPE_CHECKING:
    from xpcsjax.optimization.nlsq.strategies.chunking import StratificationDiagnostics

logger = get_logger(__name__)

# Closed sets for optimization status fields. Kept as Literals so existing string
# comparisons (e.g. ``convergence_status == "converged"``) keep working at runtime
# while static checkers gain exhaustiveness over the allowed values.
ConvergenceStatus = Literal[
    "converged",
    "max_iter",
    "failed",
    "partial",
    # Out-of-core L-M loop abort reasons (strategies/out_of_core.py), distinct
    # from ordinary "max_iter" exhaustion.
    "non_finite_gradient",
    "line_search_stalled",
    "unknown",
]
QualityFlag = Literal["good", "marginal", "poor", "unknown"]


@dataclass
class FunctionEvaluationCounter:
    """Callable wrapper that counts how many times it is invoked.

    Used to track the number of model/residual evaluations during a fit.

    Attributes
    ----------
    fn : Callable[..., Any]
        The wrapped callable; forwarded to verbatim on each invocation.
    count : int
        Running count of invocations, incremented before each forwarded call.
    """

    fn: Callable[..., Any]
    count: int = 0

    def __call__(self, *args, **kwargs):
        """Increment :attr:`count` and forward the call to :attr:`fn`."""
        self.count += 1
        return self.fn(*args, **kwargs)


@dataclass
class OptimizationResult:
    """Complete NLSQ fit result with parameters, quality metrics, and diagnostics.

    The single return type of :func:`xpcsjax.optimization.nlsq.fit_nlsq` for both
    the homodyne (``laminar_flow`` / ``static_*``) and heterodyne
    (``two_component``) physics models. The dataclass enforces its own
    invariants in :meth:`__post_init__`: a ``convergence_status='converged'``
    result must have non-empty, finite ``parameters``; a ``quality_flag='good'``
    result must have a finite ``reduced_chi_squared``; and ``uncertainties`` /
    ``covariance`` shapes must agree with the parameter count. Illegal
    combinations raise :class:`ValueError` at construction.

    Parameters follow the scaling-first ``[scaling | physics]`` layout for
    heterodyne results (homodyne is also scaling-first). When the split point is
    known it is recorded in :attr:`n_physics`, which enables the
    :attr:`physics_parameters` and :attr:`scaling_parameters` accessors; prefer
    those over hardcoded slicing.

    Attributes
    ----------
    parameters : numpy.ndarray
        Converged parameter values in scaling-first ``[scaling | physics]``
        order. Empty on a ``failed`` / ``partial`` result.
    uncertainties : numpy.ndarray
        One-sigma standard deviations from the covariance-matrix diagonal.
        ``NaN`` on a global-escape result (no covariance solve was performed;
        see Notes).
    covariance : numpy.ndarray
        Full ``(n_params, n_params)`` parameter covariance matrix. All-``NaN``
        on a global-escape result. For heterodyne ``individual`` mode the
        off-diagonal blocks are zero **by construction** (sequential per-angle
        fits with held-fixed scaling), flagged via
        ``nlsq_diagnostics['covariance_structure'] == 'block_diagonal_sequential'``.
    chi_squared : float
        Sum of squared residuals at the optimum.
    reduced_chi_squared : float
        ``chi_squared / (n_data - n_params)``. The ``laminar_flow`` routes that
        zero some residuals leave those rows out of ``n_data`` and report
        ``NaN`` when no degrees of freedom are left: stratified least squares
        and streaming count the rows off the diagonal with a finite sigma above
        1e-10; the in-memory fit on angle-stratified data and the out-of-core
        fit count the rows off the diagonal whose sigma is not ``+inf``.
    convergence_status : {'converged', 'max_iter', 'failed', 'partial'}
        Terminal optimizer state. ``'partial'`` denotes a degraded path that
        produced usable parameters without a full convergence guarantee.
    iterations : int
        Number of optimizer iterations. ``0`` on a global-escape result, where
        the kept vector came from CMA-ES / multistart rather than a
        trust-region solve (see Notes).
    execution_time : float
        Wall-clock fit time in seconds.
    device_info : dict[str, Any]
        Compute device description (CPU-only).
    recovery_actions : list[str], optional
        Error-recovery / fallback actions taken during the fit. Empty by
        default.
    quality_flag : {'good', 'marginal', 'poor', 'unknown'}, optional
        Heuristic fit-quality label derived from ``reduced_chi_squared``; an unweighted
        fit that explains nothing, and any fit that lost its diffusion term, is
        ``'poor'`` (:func:`flag_unexplained_fit`).
        Defaults to ``'good'``.
    streaming_diagnostics : dict[str, Any] | None, optional
        Per-chunk diagnostics from the hybrid-streaming path; ``None`` for
        in-memory fits.
    stratification_diagnostics : StratificationDiagnostics | None, optional
        Angle-stratified chunking diagnostics; ``None`` when stratification did
        not run.
    nlsq_diagnostics : dict[str, Any] | None, optional
        Path-specific NLSQ diagnostics. Carries the symmetric anti-degeneracy
        activation keys (``hierarchical_active``, ``regularization_active``,
        ``shear_weighting``, ``gradient_monitor``) and, on a global escape, the
        ``global_escape`` tag. For heterodyne this is also where mode-specific
        per-angle data lives (``chi2_per_angle``, ``parameter_names``,
        ``contrast_per_angle`` / ``offset_per_angle``,
        ``covariance_structure``).
    sigma_is_default : bool, optional
        ``True`` when the fit used the default unit ``sigma`` (no per-point
        uncertainty was supplied in ``data``), in which case
        ``reduced_chi_squared`` is sigma-normalized rather than an absolute
        goodness-of-fit. Defaults to ``False``.
    n_physics : int | None, optional
        Length of the trailing physics block in :attr:`parameters` (the
        canonical scaling-first ``[scaling | physics]`` layout). Enables the
        :attr:`physics_parameters` / :attr:`scaling_parameters` accessors;
        ``None`` when the physics/scaling split is unknown (e.g. homodyne paths
        with no scaling tail).

    Notes
    -----
    **Global-escape contract.** When a heterodyne joint CMA-ES or multistart
    escape produces the kept vector, the result is tagged
    ``nlsq_diagnostics['global_escape']`` (read it via :attr:`global_escape`)
    and, *by construction*, carries all-``NaN`` covariance / uncertainties and
    ``iterations == 0`` — no covariance solve is run on the kept vector. This is
    an intentional, documented invariant, not a missing computation.

    See Also
    --------
    xpcsjax.optimization.nlsq.fit_nlsq : Single-entry fit returning this type.

    Examples
    --------
    >>> from xpcsjax import fit_nlsq
    >>> result = fit_nlsq(data, "config.yaml")  # doctest: +SKIP
    >>> result.success  # doctest: +SKIP
    True
    >>> result.reduced_chi_squared  # doctest: +SKIP
    1.07
    >>> result.parameters  # doctest: +SKIP
    array([...])
    >>> # Physics/scaling split (when n_physics is known, e.g. heterodyne):
    >>> result.physics_parameters  # doctest: +SKIP
    array([...])
    >>> # Detect a global-escape result (NaN covariance, iterations == 0):
    >>> result.global_escape  # doctest: +SKIP
    'cmaes'
    """

    parameters: np.ndarray
    uncertainties: np.ndarray
    covariance: np.ndarray
    chi_squared: float
    reduced_chi_squared: float
    convergence_status: ConvergenceStatus
    iterations: int
    execution_time: float
    device_info: dict[str, Any]
    recovery_actions: list[str] = field(default_factory=list)
    quality_flag: QualityFlag = "good"
    streaming_diagnostics: dict[str, Any] | None = None
    stratification_diagnostics: StratificationDiagnostics | None = None
    nlsq_diagnostics: dict[str, Any] | None = None
    sigma_is_default: bool = False
    # Length of the trailing physics block in ``parameters`` (the canonical
    # scaling-first ``[scaling | physics]`` layout). Enables the typed
    # physics/scaling accessors; ``None`` when the split is unknown (e.g.
    # homodyne paths that do not carry a scaling tail).
    n_physics: int | None = None

    def __post_init__(self) -> None:
        """Enforce result invariants so illegal states cannot be constructed.

        H-2: the central result type previously trusted every one of its ~15
        construction sites to assemble a coherent object, so a result could claim
        ``convergence_status='converged'`` with empty or non-finite parameters, or
        carry a covariance whose shape disagreed with the parameter vector
        (silently producing wrong error bars). These checks make that
        unrepresentable while staying tolerant of legitimate failed/partial
        results (empty parameters with a non-converged status) and of placeholder
        arrays passed on degraded paths.
        """
        params = np.asarray(self.parameters)
        n = int(params.size)

        if self.convergence_status == "converged":
            if n == 0:
                raise ValueError(
                    "OptimizationResult: convergence_status='converged' requires "
                    "non-empty parameters (got an empty array)."
                )
            if not np.all(np.isfinite(params)):
                n_bad = int(np.sum(~np.isfinite(params)))
                raise ValueError(
                    "OptimizationResult: convergence_status='converged' but "
                    f"{n_bad} of {n} parameter(s) are non-finite (NaN/Inf)."
                )

        # A 'good' fit must have a finite objective. This blocks the
        # data-integrity failure mode where a non-finite reduced chi-squared
        # (e.g. NaN residuals from corrupt input) surfaces as a confidently
        # "good" scientific result.
        if self.quality_flag == "good" and not np.isfinite(self.reduced_chi_squared):
            raise ValueError(
                "OptimizationResult: quality_flag='good' requires a finite "
                f"reduced_chi_squared (got {self.reduced_chi_squared})."
            )

        if self.uncertainties is not None:
            unc = np.asarray(self.uncertainties)
            if unc.ndim == 1 and unc.size and unc.size != n:
                raise ValueError(
                    f"OptimizationResult: uncertainties length {unc.size} does not "
                    f"match number of parameters {n}."
                )

        if self.covariance is not None:
            cov = np.asarray(self.covariance)
            if cov.ndim == 2 and cov.size and cov.shape != (n, n):
                raise ValueError(
                    f"OptimizationResult: covariance shape {cov.shape} does not "
                    f"match ({n}, {n}) for the parameter vector."
                )

    @property
    def success(self) -> bool:
        """Whether the fit converged (``convergence_status == 'converged'``).

        Provided for backward compatibility with SciPy-style result objects.
        """
        return self.convergence_status == "converged"

    @property
    def message(self) -> str:
        """Human-readable one-line summary of the optimization outcome."""
        if self.convergence_status == "converged":
            return f"Optimization converged successfully. chi2={self.chi_squared:.6f}"
        if self.convergence_status == "max_iter":
            return "Optimization stopped: maximum iterations reached"
        return f"Optimization failed: {self.convergence_status}"

    @property
    def physics_parameters(self) -> np.ndarray:
        """Trailing physics block of :attr:`parameters` (requires :attr:`n_physics`).

        Reads the TAIL of the canonical scaling-first ``[scaling | physics]``
        layout so callers stop slicing by hardcoded offsets — the root of past
        scaling mis-application bugs.

        Raises
        ------
        ValueError
            If :attr:`n_physics` is ``None`` (the split point is unknown).
        """
        if self.n_physics is None:
            raise ValueError(
                "physics_parameters requires n_physics to be set on the result "
                "(the physics/scaling split point is unknown)."
            )
        n = self.n_physics
        return np.asarray(self.parameters)[-n:] if n > 0 else np.asarray([])

    @property
    def scaling_parameters(self) -> np.ndarray:
        """Leading scaling block of :attr:`parameters` (requires :attr:`n_physics`).

        Reads the HEAD of the canonical scaling-first ``[scaling | physics]``
        layout.

        Raises
        ------
        ValueError
            If :attr:`n_physics` is ``None`` (the split point is unknown).
        """
        if self.n_physics is None:
            raise ValueError(
                "scaling_parameters requires n_physics to be set on the result "
                "(the physics/scaling split point is unknown)."
            )
        n = self.n_physics
        return np.asarray(self.parameters)[:-n] if n > 0 else np.asarray(self.parameters)

    @property
    def global_escape(self) -> str | None:
        """Global-escape tag from :attr:`nlsq_diagnostics`, or ``None``.

        Typed accessor for ``nlsq_diagnostics['global_escape']`` so a misspelled
        key cannot silently read as "no escape". A non-``None`` value (e.g.
        ``'cmaes'`` / ``'multistart'``) marks a result whose kept vector came
        from a global optimizer; such results carry ``NaN`` covariance and
        ``iterations == 0`` by construction (see the class Notes).
        """
        if not self.nlsq_diagnostics:
            return None
        tag = self.nlsq_diagnostics.get("global_escape")
        return str(tag) if tag is not None else None


@dataclass
class UseSequentialOptimization:
    """Marker indicating sequential per-angle optimization should be used.

    This is returned by _apply_stratification_if_needed when conditions require
    sequential per-angle optimization as a fallback strategy.

    Attributes
    ----------
    data : Any
        Original XPCS data object.
    reason : str
        Why sequential optimization is needed.
    """

    data: Any
    reason: str


def quality_flag_from_reduced_chi2(reduced_chi_squared: float) -> QualityFlag:
    """Map a reduced chi-squared to the ``good``/``marginal``/``poor`` bands.

    Single owner of the ``<1.5`` / ``<3.0`` thresholds, previously copy-pasted
    at four call sites across ``wrapper.py`` and ``core.py``. Without measured errors
    these bands have no scale; :func:`flag_unexplained_fit` corrects the label then.
    """
    if reduced_chi_squared < 1.5:
        return "good"
    if reduced_chi_squared < 3.0:
        return "marginal"
    return "poor"


# RMS misfit over the spread of the data about each angle's mean, from which a fit counts
# as explaining nothing: a constant per angle scores 1, and 0.99 is 2 % of the variance.
# The wrapper retries such a fit once; the label below judges what is left.
UNEXPLAINED_NRMSE = 0.99

UNEXPLAINED_FIT_MESSAGE = (
    "The fit explains none of the variation in the data (no better than a constant per angle) "
    "and its parameters have no usable covariance; quality is 'poor' although the reduced "
    "chi-squared (%.3g) is low, because that number has no scale without measured errors."
)

LOST_DIFFUSION_MESSAGE = (
    "The fit lost its diffusion term: D0*t^alpha + D_offset is at or below zero at every frame, "
    "so D0, alpha and D_offset no longer affect the model and their values mean nothing; "
    "quality is 'poor'."
)


def warn_poor_fit(
    log: Any, reduced_chi_squared: float, *, explains_data: bool, diffusion_lost: bool
) -> None:
    """Log the one warning that says why a fit was labelled ``"poor"``."""
    text = " ".join(
        message
        for message, applies in (
            (UNEXPLAINED_FIT_MESSAGE, not explains_data),
            (LOST_DIFFUSION_MESSAGE, diffusion_lost),
        )
        if applies
    )
    log.warning(text, *([] if explains_data else [reduced_chi_squared]))


def fit_lost_diffusion_term(
    result: OptimizationResult, n_physical: int, time_array: Any, dt: float
) -> bool:
    """Whether a finished homodyne fit has no diffusion term left (#166).

    True when D(t) is at its floor at every frame
    (:func:`~xpcsjax.core.physics_utils.diffusion_term_is_lost`) and the fit has no usable
    covariance. The second sign keeps out a fit whose diffusion parameters were all held there.

    Parameters
    ----------
    result : OptimizationResult
        A static or ``laminar_flow`` fit; the physics is the tail of ``parameters`` in every
        scaling layout. Not for ``two_component``, whose parameters mean something else.
    n_physical : int
        Number of physical parameters: 3 for the static modes, 7 for ``laminar_flow``.
    time_array : array_like
        Times of the fitted grid [s].
    dt : float
        Frame time step [s].
    """
    from xpcsjax.core.physics_utils import diffusion_term_is_lost

    return bool(
        (result.nlsq_diagnostics or {}).get("covariance_is_placeholder")
    ) and diffusion_term_is_lost(time_array, result.parameters[-n_physical:], dt)


def flag_unexplained_fit(
    result: OptimizationResult, g2: Any, *, diffusion_lost: bool = False, warn: bool = True
) -> None:
    """Label a homodyne fit ``"poor"`` when it explains nothing (#165) or lost its diffusion term.

    A lost diffusion term (``diffusion_lost``, #166) is judged for weighted fits too: it is a
    property of the fitted parameters, whatever scale chi-squared has. The result then carries
    ``nlsq_diagnostics["diffusion_term_lost"] = True``.

    The rule for a fit that explains nothing covers unweighted fits only. Both signs are
    needed: the misfit reaches :data:`UNEXPLAINED_NRMSE` of the data's spread, and the
    least-squares solve left no usable covariance. A good fit to very noisy data has the first
    sign only; a rank-deficient fit that describes the data has the second only. Such a result
    also carries ``nlsq_diagnostics["explains_data"] = False``.

    The spread is taken about each angle's own mean, off the diagonal. The pooled spread of
    ``service/fit_quality.py`` includes the offsets between angles, which a flat line fits.

    Parameters
    ----------
    result : OptimizationResult
        The fit to judge, changed in place.
    g2 : array_like
        The fitted ``(n_phi, n_t1, n_t2)`` data; the misfit of any other layout is not judged.
    diffusion_lost : bool, default False
        The verdict of :func:`fit_lost_diffusion_term`.
    warn : bool, default True
        Log the reason. Off for the starts of a multi-start run, which logs its winner.
    """
    explains_data = not _explains_nothing(result, g2)
    if explains_data and not diffusion_lost:
        return
    verdict: dict[str, Any] = {}
    if not explains_data:
        verdict["explains_data"] = False
    if diffusion_lost:
        verdict["diffusion_term_lost"] = True
    result.nlsq_diagnostics = {**(result.nlsq_diagnostics or {}), **verdict}
    if result.quality_flag == "unknown":
        return
    relabelled = result.quality_flag != "poor"
    result.quality_flag = "poor"
    if warn and (relabelled or diffusion_lost):
        warn_poor_fit(
            logger,
            result.reduced_chi_squared,
            explains_data=explains_data,
            diffusion_lost=diffusion_lost,
        )


def _explains_nothing(result: OptimizationResult, g2: Any) -> bool:
    """Whether both signs of :func:`flag_unexplained_fit`'s misfit rule hold."""
    from xpcsjax.optimization.nlsq.core import _DEFAULT_SIGMA

    # What chi-squared was divided by; a basis that is absent here carries real weights.
    divisor = {
        "none_unweighted": 1.0,
        "data_uniform_dropped": 1.0,
        "data_dropped": 1.0,
        "default_constant_0.01": _DEFAULT_SIGMA,
    }.get(result.device_info.get("sigma_basis", ""))
    diagnostics = result.nlsq_diagnostics
    if (
        divisor is None
        or result.quality_flag == "unknown"
        or not diagnostics
        or not diagnostics.get("covariance_is_placeholder")
        # A CMA-ES search without a least-squares refinement never has a covariance.
        or result.device_info.get("nlsq_refined") is False
        or np.ndim(g2) != 3
    ):
        return False
    g2 = np.asarray(g2)
    # The static standard route also counts the (interpolated) diagonal in chi-squared, so
    # a flat line there scores slightly above 1.
    off_diagonal = np.ones(g2.shape[1:], dtype=bool)
    np.fill_diagonal(off_diagonal, False)
    spread = sum(float(np.var(slab[off_diagonal], dtype=np.float64)) for slab in g2)
    spread *= int(np.count_nonzero(off_diagonal))
    # False for NaN data, and for constant data, whose spread is only rounding.
    floor = g2.size * (1e-12 * max(abs(float(g2.min())), abs(float(g2.max())))) ** 2
    return bool(spread > floor and result.chi_squared * divisor**2 >= UNEXPLAINED_NRMSE**2 * spread)


def sigma_basis_of(sigma: Any, is_default: bool, *, dropped_uniform: bool = False) -> str:
    """Name what a route divided its residuals by, as ``fit_quality.sigma_source`` labels it.

    ``sigma`` is the array the solve was handed (``None`` means unit weights: the
    route divided by 1) and ``is_default`` is ``data.sigma_is_default``, true when
    that array is the 0.01 placeholder. ``dropped_uniform`` is the standard route,
    which discards a ``sigma`` that is the same everywhere before it solves, so it
    divided by nothing.
    """
    if sigma is None:
        return "none_unweighted"
    if is_default:
        return "none_unweighted" if dropped_uniform else "default_constant_0.01"
    return "data_uniform_dropped" if dropped_uniform else "data"
