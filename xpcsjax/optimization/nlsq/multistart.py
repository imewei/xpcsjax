"""Multi-start NLSQ optimization with Latin Hypercube Sampling.

This module implements multi-start optimization to explore the parameter space
and avoid local minima. All datasets use the FULL strategy (N complete fits).

NOTE: Subsampling is explicitly NOT supported per project requirements.
Numerical precision and reproducibility take priority over computational speed.

Part of the homodyne architecture.
"""

from __future__ import annotations

import math
import multiprocessing
import os
import pickle
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, TimeoutError, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import qmc

from xpcsjax.config.instrument_settings import InstrumentSettingsError
from xpcsjax.config.parameter_registry import get_registry
from xpcsjax.optimization.exceptions import AntiDegeneracyConfigError
from xpcsjax.optimization.nlsq.chunked_gls import marker_notes
from xpcsjax.optimization.nlsq.covariance import finalize_covariance
from xpcsjax.optimization.nlsq.parameter_utils import (
    ResolvedPhysicalParameters,
    zero_fixed_uncertainties,
)
from xpcsjax.optimization.nlsq.progress import MultiStartProgressTracker
from xpcsjax.optimization.nlsq.recovery import DROPPED_CHUNKS_NOTE
from xpcsjax.utils.logging import get_logger

# Seconds allowed per round of parallel starts. The batch deadline is this times the
# number of rounds; when it passes, the starts rerun sequentially.
_WORKER_TIMEOUT = 1800  # 30 minutes

# Maximum data points for parallel execution
# Beyond this, sequential execution is used to avoid memory/serialization issues
# 5 workers × 1M points × ~100 bytes/point = ~500MB serialization overhead per worker
_MAX_POINTS_FOR_PARALLEL = 500_000  # 500K points

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from xpcsjax.optimization.nlsq.results import (
        ConvergenceStatus,
        OptimizationResult,
        QualityFlag,
    )

logger = get_logger(__name__)

MIXED_LATIN_HYPERCUBE = "mixed_latin_hypercube"
# How far its local starts lie from the configured values; the spread measured in #170.
LOCAL_START_FACTOR = 3.0


# =============================================================================
# Configuration Dataclass
# =============================================================================


@dataclass
class MultiStartConfig:
    """Configuration for multi-start optimization.

    Attributes
    ----------
    enable : bool
        Whether to use multi-start optimization. Default: False.
    n_starts : int
        Number of starting points to generate. Default: 10.
    seed : int
        Random seed for reproducibility. Default: 42.
    sampling_strategy : str
        Method for generating starting points. "latin_hypercube", "random" or, for
        ``laminar_flow``, "mixed_latin_hypercube" (see ``generate_mixed_starts``).
    custom_starts : list[list[float]] | None
        User-provided custom starting points to include alongside generated starts.
    n_workers : int
        Number of parallel workers. 0 = auto (min of n_starts, cpu_count).
    use_screening : bool
        Whether to drop generated starts before fitting. Default: False. The screening cost of
        ``fit_nlsq`` and ``fit_nlsq_multistart`` is the distance from the middle of the bounds; it
        does not look at the data, so it also drops starts that would reach the best minimum.
    screen_keep_fraction : float
        Fraction of starting points to keep after screening.
    refine_top_k : int
        Number of top solutions to refine with tighter tolerance.
    refinement_ftol : float
        Function tolerance for refinement phase.
    degeneracy_threshold : float
        Chi-squared similarity threshold for degeneracy detection.
    """

    enable: bool = False
    # 10 satisfies LHS coverage heuristic (n_starts ≥ n_params) for typical XPCS physics fits
    # (4–8 physics params). Raise for individual heterodyne modes with large n_phi.
    n_starts: int = 10
    seed: int = 42
    sampling_strategy: str = "latin_hypercube"
    custom_starts: list[list[float]] | None = None
    n_workers: int = 0
    use_screening: bool = False
    screen_keep_fraction: float = 0.5
    refine_top_k: int = 3
    refinement_ftol: float = 1e-12
    degeneracy_threshold: float = 0.1
    # M-7: when every start fails, the "best" result is a failed one carrying
    # initial-guess parameters. Callers that only check chi_squared (not
    # .success) could silently proceed with it. Opt-in to a hard RuntimeError.
    raise_on_total_failure: bool = False
    # Solver progress settings (NLSQConfig.enable_progress_bar / verbose); defaults keep the
    # multi-start progress bar on for callers that build this config directly.
    enable_progress_bar: bool = True
    verbose: int = 1
    # Ranking objective of this run: "linear" ranks by ``chi_squared`` (the legacy rule); any
    # other loss ranks by ``SingleStartResult.data_cost``, the configured-loss cost of the
    # data-only residual. A start with a non-finite one is ineligible; one with none is unscored
    # and ranks after every scored start (by chi^2).
    ranking_loss: str = "linear"

    @classmethod
    def from_nlsq_config(cls, nlsq_config: Any) -> MultiStartConfig:
        """Create MultiStartConfig from NLSQConfig.

        Parameters
        ----------
        nlsq_config : NLSQConfig
            NLSQ configuration object.

        Returns
        -------
        MultiStartConfig
            Multi-start configuration.
        """
        # Handle custom_starts if present in NLSQConfig
        custom_starts = getattr(nlsq_config, "multi_start_custom_starts", None)

        return cls(
            enable=nlsq_config.enable_multi_start,
            n_starts=nlsq_config.multi_start_n_starts,
            seed=nlsq_config.multi_start_seed,
            sampling_strategy=nlsq_config.multi_start_sampling_strategy,
            custom_starts=custom_starts,
            n_workers=nlsq_config.multi_start_n_workers,
            use_screening=nlsq_config.multi_start_use_screening,
            screen_keep_fraction=nlsq_config.multi_start_screen_keep_fraction,
            refine_top_k=nlsq_config.multi_start_refine_top_k,
            refinement_ftol=nlsq_config.multi_start_refinement_ftol,
            degeneracy_threshold=nlsq_config.multi_start_degeneracy_threshold,
            enable_progress_bar=getattr(nlsq_config, "enable_progress_bar", True),
            verbose=getattr(nlsq_config, "verbose", 1),
            ranking_loss=_loss_of(nlsq_config),
        )

    def to_nlsq_global_config(self) -> Any:
        """Convert to NLSQ's GlobalOptimizationConfig.

        Returns
        -------
        GlobalOptimizationConfig
            NLSQ global optimization configuration.

        Raises
        ------
        ImportError
            If NLSQ GlobalOptimizationConfig is not available.

        Notes
        -----
        Maps homodyne's multi-start configuration to NLSQ's GlobalOptimizationConfig:
        - sampling_strategy -> sampler (lhs, sobol, halton)
        - use_screening -> elimination_rounds (0 if disabled)
        - screen_keep_fraction -> elimination_fraction (inverted)
        """
        try:
            from nlsq.global_optimization import GlobalOptimizationConfig
        except ImportError as e:
            raise ImportError(
                "NLSQ GlobalOptimizationConfig not available. Please install NLSQ: pip install nlsq"
            ) from e

        # Map sampling strategy to NLSQ sampler
        sampler_map = {
            "latin_hypercube": "lhs",
            "lhs": "lhs",
            "sobol": "sobol",
            "halton": "halton",
            "random": "lhs",  # Fallback random to LHS
        }
        sampler = sampler_map.get(self.sampling_strategy, "lhs")

        # Map screening to elimination rounds. ``screen_keep_fraction`` is the
        # TOTAL fraction of starts to retain after screening. NLSQ applies
        # ``elimination_fraction`` PER ROUND, so a flat ``1 - keep_fraction``
        # over 3 rounds over-eliminates (keep=0.5 -> 0.5**3 = 12.5% retained,
        # not 50%). Derive the per-round fraction so the compounded retention
        # equals keep_fraction: keep == (1 - per_round) ** rounds.
        elimination_rounds = 3 if self.use_screening else 0
        if elimination_rounds > 0:
            per_round_keep = self.screen_keep_fraction ** (1.0 / elimination_rounds)
            elimination_fraction = 1.0 - per_round_keep
        else:
            elimination_fraction = 1.0 - self.screen_keep_fraction

        # ``sampler`` is a Literal['lhs','sobol','halton'] in NLSQ's API but
        # comes from a free-text config field here. Validation upstream
        # guarantees it's one of the three; cast to keep mypy quiet without
        # adding a redundant runtime ``assert sampler in {...}``.
        from typing import Literal, cast

        return GlobalOptimizationConfig(
            n_starts=self.n_starts,
            sampler=cast(Literal["lhs", "sobol", "halton"], sampler),
            elimination_rounds=elimination_rounds,
            elimination_fraction=elimination_fraction,
        )


# =============================================================================
# Result Dataclasses
# =============================================================================


@dataclass
class SingleStartResult:
    """Result from a single starting point optimization.

    Attributes
    ----------
    start_idx : int
        Index of the starting point in the LHS sequence.
    initial_params : NDArray[np.float64]
        Initial parameter values used.
    final_params : NDArray[np.float64]
        Optimized parameter values.
    chi_squared : float
        Final chi-squared value.
    reduced_chi_squared : float
        Chi-squared divided by degrees of freedom.
    success : bool
        Whether optimization converged successfully.
    status : int
        Optimizer status code.
    message : str
        Optimizer status message.
    n_iterations : int
        Number of optimization iterations.
    n_fev : int
        Number of function evaluations.
    wall_time : float
        Execution time in seconds.
    hessian : NDArray[np.float64] | None
        Hessian matrix at solution.
    covariance : NDArray[np.float64] | None
        Parameter covariance matrix.
    jacobian : NDArray[np.float64] | None
        Final Jacobian matrix.
    recovery_actions : list[str]
        The start's recovery actions, including any dropped-chunk notes.
    data_cost : float | None
        Internal: the configured-loss cost of the data-only residual at ``final_params``
        (no penalty rows). ``None`` = not supplied; only ``ranking_loss != "linear"`` reads it.
    approximation_markers : dict[str, Any]
        Combined-fit markers (``chunked_gls_approximation`` ...) of the start's fit.
    explains_data : bool
        False when ``results.flag_unexplained_fit`` found that the start's fit explains nothing.
    diffusion_term_lost : bool
        True when the start's fit lost its diffusion term (``results.fit_lost_diffusion_term``).
    structured_misfit : bool
        True when the start's fit left a structured misfit (``results.fit_has_structured_misfit``).
    """

    start_idx: int
    initial_params: NDArray[np.float64]
    final_params: NDArray[np.float64]
    chi_squared: float
    reduced_chi_squared: float = float("inf")
    success: bool = False
    status: int = 0
    message: str = ""
    n_iterations: int = 0
    n_fev: int = 0
    wall_time: float = 0.0
    hessian: NDArray[np.float64] | None = None
    covariance: NDArray[np.float64] | None = None
    jacobian: NDArray[np.float64] | None = None
    recovery_actions: list[str] = field(default_factory=list)
    data_cost: float | None = None
    approximation_markers: dict[str, Any] = field(default_factory=dict)
    explains_data: bool = True
    diffusion_term_lost: bool = False
    structured_misfit: bool = False


def _rank_chi2(result: SingleStartResult) -> float:
    """Ranking key: a NaN chi-squared sorts last (``min`` would keep a leading NaN)."""
    return np.inf if np.isnan(result.chi_squared) else result.chi_squared


def _loss_of(nlsq_config: Any) -> str:
    """Return the configured loss name of ``nlsq_config``; ``linear`` (legacy ranking) if absent."""
    loss = getattr(nlsq_config, "loss", None)
    return loss if isinstance(loss, str) else "linear"


def _rank_key(result: SingleStartResult, loss: str) -> tuple[int, float]:
    """Return the ranking key ``(tier, value)`` of a start under ``loss``; lower wins.

    Tier 0 is a scored start (value: the finite configured-loss ``data_cost``). Tier 1 is an
    unscored start: its route attached no cost (a route that is not loss-aware yet), so it ranks
    after every scored start and among its peers by chi-squared. Tier 2 is an ineligible start:
    a cost that is not finite, parameters that are not finite, a fit that dropped chunks (a
    recovery note), or an unscored start whose chi-squared is not finite. A dropped-chunk start
    keeps its score as the value, so dropped starts still order among themselves.
    ``linear`` is the legacy chi-squared order (every start tier 0).
    """
    if loss == "linear":
        return 0, _rank_chi2(result)
    if not np.all(np.isfinite(np.asarray(result.final_params, dtype=np.float64))):
        return 2, np.inf
    cost = result.data_cost
    if cost is None:
        # No cost to check, so the fit itself must at least be finite.
        key = (1, _rank_chi2(result)) if math.isfinite(result.chi_squared) else (2, np.inf)
    else:
        key = (0, float(cost)) if math.isfinite(cost) else (2, np.inf)
    if any(a.startswith(DROPPED_CHUNKS_NOTE) for a in result.recovery_actions):
        return 2, key[1]  # incomplete: never eligible, whatever its score
    return key


def _eligible(result: SingleStartResult, loss: str) -> bool:
    """Whether ``result`` may win or be refined: it succeeded and has no non-finite cost."""
    return bool(result.success) and _rank_key(result, loss)[0] < 2


def _failed(result: SingleStartResult, why: str) -> SingleStartResult:
    """Return a failed copy of ``result``; a worker's own result is never mutated."""
    return replace(result, success=False, message=f"{why}; {result.message}".rstrip("; "))


@dataclass
class MultiStartResult:
    """Aggregated results from multi-start optimization.

    Attributes
    ----------
    best : SingleStartResult
        Best result by chi-squared.
    all_results : list[SingleStartResult]
        All optimization results.
    config : MultiStartConfig
        Configuration used.
    strategy_used : str
        Strategy that was used (always "full").
    n_successful : int
        Number of successful optimizations.
    n_unique_basins : int
        Number of distinct local minima found.
    degeneracy_detected : bool
        Whether parameter degeneracy was detected.
    total_wall_time : float
        Total execution time in seconds.
    screening_costs : NDArray[np.float64] | None
        Initial costs from screening phase.
    basin_labels : NDArray[np.int64] | None
        Cluster labels for each result.
    resolved_physical : ResolvedPhysicalParameters | None
        Which physical parameters were held; they report zero uncertainty.
    """

    best: SingleStartResult
    all_results: list[SingleStartResult]
    config: MultiStartConfig
    strategy_used: str
    n_successful: int = 0
    n_unique_basins: int = 1
    degeneracy_detected: bool = False
    total_wall_time: float = 0.0
    screening_costs: NDArray[np.float64] | None = None
    basin_labels: NDArray[np.int64] | None = None
    resolved_physical: ResolvedPhysicalParameters | None = None

    def to_optimization_result(self) -> OptimizationResult:
        """Convert MultiStartResult to OptimizationResult for CLI compatibility.

        Returns
        -------
        OptimizationResult
            Optimization result object containing the best solution with
            multi-start metadata in nlsq_diagnostics.
        """
        from xpcsjax.optimization.nlsq.results import (
            STRUCTURED_MISFIT_MESSAGE,
            OptimizationResult,
            warn_poor_fit,
        )

        best = self.best
        n_params = len(best.final_params)

        # Determine convergence status
        convergence_status: ConvergenceStatus
        if best.success:
            convergence_status = "converged"
        else:
            convergence_status = "failed"

        # Determine quality flag based on chi-squared
        quality_flag: QualityFlag
        if np.isnan(best.reduced_chi_squared):
            quality_flag = "unknown"
        elif best.reduced_chi_squared < 2.0:
            quality_flag = "good"
        elif best.reduced_chi_squared < 10.0:
            quality_flag = "marginal"
        else:
            quality_flag = "poor"
        if (not best.explains_data and quality_flag in ("good", "marginal")) or (
            best.diffusion_term_lost and quality_flag != "unknown"
        ):
            quality_flag = "poor"
            warn_poor_fit(
                logger,
                best.reduced_chi_squared,
                explains_data=best.explains_data,
                diffusion_lost=best.diffusion_term_lost,
            )
        elif best.structured_misfit and quality_flag in ("good", "marginal"):
            quality_flag = "marginal"
            logger.warning(STRUCTURED_MISFIT_MESSAGE)

        # Build multi-start diagnostics
        multistart_diagnostics = {
            "strategy_used": self.strategy_used,
            "n_starts": len(self.all_results),
            "n_successful": self.n_successful,
            "n_unique_basins": self.n_unique_basins,
            "degeneracy_detected": self.degeneracy_detected,
            "total_wall_time": self.total_wall_time,
            "best_start_idx": best.start_idx,
            **best.approximation_markers,
        }
        if not best.explains_data:
            multistart_diagnostics["explains_data"] = False
        if best.diffusion_term_lost:
            multistart_diagnostics["diffusion_term_lost"] = True
        if best.structured_misfit:
            multistart_diagnostics["structured_misfit"] = True

        # ONE covariance rule (covariance.finalize_covariance): an absent or
        # non-real best covariance is all-NaN + covariance_is_placeholder, never
        # zeros / identity that read as measured values.
        # A held value has zero variance by design, so judge the free block
        # alone (physics is the tail); held rows are zero beside it.
        free = np.ones(n_params, dtype=bool)
        if self.resolved_physical is not None:
            mask = self.resolved_physical.free_mask
            free[-mask.size :] = mask
            hold = self.resolved_physical.head_hold(n_params - mask.size)
            if hold is not None:
                free[: n_params - mask.size] = hold[0]
        block = None
        if best.covariance is not None and np.shape(best.covariance) == (n_params, n_params):
            block = np.asarray(best.covariance)[np.ix_(free, free)]
        free_cov, free_unc, _ms_placeholder = finalize_covariance(block, int(free.sum()))
        _ms_cov = np.full((n_params, n_params), np.nan if _ms_placeholder else 0.0)
        _ms_cov[np.ix_(free, free)] = free_cov
        _ms_unc = np.full(n_params, np.nan)
        _ms_unc[free] = free_unc
        _ms_unc = zero_fixed_uncertainties(_ms_unc, self.resolved_physical)
        multistart_diagnostics["covariance_is_placeholder"] = bool(_ms_placeholder)

        dropped = [a for a in best.recovery_actions if a.startswith(DROPPED_CHUNKS_NOTE)]
        if dropped:
            convergence_status, quality_flag = "partial", "unknown"

        return OptimizationResult(
            parameters=best.final_params,
            uncertainties=_ms_unc,
            covariance=_ms_cov,
            chi_squared=best.chi_squared,
            reduced_chi_squared=best.reduced_chi_squared,
            convergence_status=convergence_status,
            iterations=best.n_iterations,
            execution_time=self.total_wall_time,
            device_info={"type": "cpu", "multistart": True},
            # the winner's combined-fit notes ride along with its markers (metadata only)
            recovery_actions=[*dropped, *marker_notes(best.approximation_markers)],
            quality_flag=quality_flag,
            nlsq_diagnostics=multistart_diagnostics,
        )


# =============================================================================
# Helper Functions
# =============================================================================


def _get_phi_from_data(data: dict[str, Any]) -> NDArray[np.float64] | None:
    """Extract phi array from data dictionary, handling numpy array truthiness.

    Parameters
    ----------
    data : dict
        Data dictionary that may contain 'phi' or 'phi_angles_list'.

    Returns
    -------
    NDArray | None
        Phi array if found, None otherwise.
    """
    phi = data.get("phi")
    if phi is not None:
        return np.asarray(phi)
    phi = data.get("phi_angles_list")
    if phi is not None:
        return np.asarray(phi)
    return None


def _get_dataset_size(data: dict[str, Any]) -> int:
    """Calculate total number of data points from data dictionary.

    This function handles both test fixtures (where 'phi' is flattened with
    repeated angles) and actual XPCS data (where 'phi_angles_list' contains
    only unique angles and 'g2'/'c2_exp' contains the actual 3D data).

    Parameters
    ----------
    data : dict
        Data dictionary that may contain:
        - 'g2' or 'c2_exp': Experimental data array (n_phi, n_t1, n_t2)
        - 'phi' or 'phi_angles_list': Phi angles

    Returns
    -------
    int
        Total number of data points.

    Raises
    ------
    ValueError
        If no valid data array is found.
    """
    # First, try to get size from actual data arrays (most reliable)
    for key in ("g2", "c2_exp"):
        arr = data.get(key)
        if arr is not None:
            arr = np.asarray(arr)
            return int(arr.size)

    # Fallback: calculate from phi array
    # This handles test fixtures where phi is already flattened
    phi = _get_phi_from_data(data)
    if phi is not None:
        return len(np.asarray(phi).ravel())

    raise ValueError("Cannot determine dataset size: no 'g2', 'c2_exp', or 'phi' found")


# =============================================================================
# Core Functions: Bounds Validation
# =============================================================================


def check_zero_volume_bounds(bounds: NDArray[np.float64]) -> bool:
    """Check if parameter bounds have zero volume (all lower == upper).

    Parameters
    ----------
    bounds : NDArray[np.float64]
        Parameter bounds as (n_params, 2) array with [lower, upper] for each.

    Returns
    -------
    bool
        True if bounds have zero volume (all parameters fixed).
    """
    lower = bounds[:, 0]
    upper = bounds[:, 1]
    widths = upper - lower

    # Zero volume if all widths are effectively zero.
    # ``np.all`` returns ``np.bool_`` rather than Python ``bool``; coerce so
    # callers using the result in a Python boolean context type-check.
    return bool(np.all(np.abs(widths) < 1e-15))


def validate_n_starts_for_lhs(
    n_starts: int,
    n_params: int,
    warn: bool = True,
) -> int:
    """Validate n_starts for Latin Hypercube Sampling coverage.

    For LHS to provide meaningful coverage, n_starts should be at least n_params.
    Very large n_starts relative to parameter space may produce redundant samples.

    Parameters
    ----------
    n_starts : int
        Requested number of starting points.
    n_params : int
        Number of parameters (dimensions).
    warn : bool
        Whether to emit warnings for suboptimal settings.

    Returns
    -------
    int
        Validated n_starts (unchanged if valid).
    """
    # Minimum recommended: at least n_params for basic coverage
    if n_starts < n_params and warn:
        logger.warning(
            f"n_starts ({n_starts}) < n_params ({n_params}): "
            f"LHS coverage may be inadequate. Consider n_starts >= {n_params}."
        )

    # Very large n_starts warning (heuristic: >1000 per dimension is likely excessive)
    max_meaningful = n_params * 1000
    if n_starts > max_meaningful and warn:
        logger.warning(
            f"n_starts ({n_starts}) is very large for {n_params} parameters. "
            f"This may produce redundant samples with diminishing returns. "
            f"Consider n_starts <= {max_meaningful}."
        )

    return n_starts


# =============================================================================
# Core Functions: LHS Generation
# =============================================================================


def generate_lhs_starts(
    bounds: NDArray[np.float64],
    n_starts: int,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Generate starting points via Latin Hypercube Sampling.

    Parameters
    ----------
    bounds : NDArray[np.float64]
        Parameter bounds as (n_params, 2) array with [lower, upper] for each.
    n_starts : int
        Number of starting points to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    NDArray[np.float64]
        Starting points as (n_starts, n_params) array.
    """
    n_params = bounds.shape[0]
    lower = bounds[:, 0]
    upper = bounds[:, 1]

    # qmc.scale requires l_bounds < u_bounds in EVERY dimension. When some
    # (but not all) parameters are fixed (lower == upper) -- e.g. a config
    # that freezes one physics parameter while others vary -- sample only the
    # free dimensions via LHS and broadcast each fixed dimension's constant
    # value across all starts. check_zero_volume_bounds() already handles the
    # all-fixed case upstream by short-circuiting before this function runs.
    fixed_mask = np.abs(upper - lower) < 1e-15
    if np.any(fixed_mask):
        free_idx = np.where(~fixed_mask)[0]
        sampler = qmc.LatinHypercube(d=len(free_idx), seed=seed, optimization="random-cd")
        unit_samples = sampler.random(n=n_starts)
        scaled_free = qmc.scale(unit_samples, lower[free_idx], upper[free_idx])
        scaled_samples = np.tile(lower, (n_starts, 1))
        scaled_samples[:, free_idx] = scaled_free
        logger.debug(
            f"Generated {n_starts} LHS starting points for {len(free_idx)} free "
            f"parameters ({n_params - len(free_idx)} fixed)"
        )
        return scaled_samples

    # Use scipy's Latin Hypercube Sampling
    sampler = qmc.LatinHypercube(d=n_params, seed=seed, optimization="random-cd")
    unit_samples = sampler.random(n=n_starts)  # Samples in [0, 1]^d

    # Scale to parameter bounds
    scaled_samples = qmc.scale(unit_samples, lower, upper)

    logger.debug(f"Generated {n_starts} LHS starting points for {n_params} parameters")
    return scaled_samples


def generate_random_starts(
    bounds: NDArray[np.float64],
    n_starts: int,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Generate starting points via random uniform sampling.

    Parameters
    ----------
    bounds : NDArray[np.float64]
        Parameter bounds as (n_params, 2) array.
    n_starts : int
        Number of starting points to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    NDArray[np.float64]
        Starting points as (n_starts, n_params) array.
    """
    rng = np.random.default_rng(seed)
    n_params = bounds.shape[0]

    lower = bounds[:, 0]
    upper = bounds[:, 1]
    samples = rng.uniform(lower, upper, size=(n_starts, n_params))

    logger.debug(f"Generated {n_starts} random starting points for {n_params} parameters")
    return samples


def generate_mixed_starts(
    bounds: NDArray[np.float64],
    n_starts: int,
    seed: int,
    center: NDArray[np.float64],
    param_names: list[str],
) -> NDArray[np.float64]:
    """Generate starting points, half evenly over the bounds and half near ``center``.

    The first half (the larger one if ``n_starts`` is odd) is that of ``generate_lhs_starts``. In
    the other half, parameters on a log scale lie within a factor of ``LOCAL_START_FACTOR`` of
    ``center`` and the other physical ones within ``prior_std * log10(LOCAL_START_FACTOR)`` of it,
    both cut at the bounds. Contrast and offset still cover their bounds.

    Parameters
    ----------
    bounds : NDArray[np.float64]
        Parameter bounds as (n_params, 2) array with [lower, upper] for each.
    n_starts : int
        Number of starting points to generate.
    seed : int
        Random seed for reproducibility.
    center : NDArray[np.float64]
        Configured initial values, inside the bounds.
    param_names : list[str]
        Registry name of each parameter.

    Returns
    -------
    NDArray[np.float64]
        Starting points as (n_starts, n_params) array.
    """
    starts = generate_lhs_starts(bounds, n_starts, seed)
    n_local = n_starts // 2
    if n_local == 0:
        return starts

    registry = get_registry()
    box = np.array(bounds, dtype=np.float64)
    log_scale = np.zeros(len(box), dtype=bool)
    for i, (name, value) in enumerate(zip(param_names, center, strict=True)):
        info = registry.get_param_info(name)
        if not info.is_physical:
            continue
        # D_offset is marked log_space too, but its range includes negative values.
        log_scale[i] = info.log_space and info.min_bound > 0 and value > 0
        if log_scale[i]:
            low, high = value / LOCAL_START_FACTOR, value * LOCAL_START_FACTOR
        else:
            spread = (info.prior_std or 0.0) * math.log10(LOCAL_START_FACTOR)
            low, high = value - spread, value + spread
        box[i] = max(low, box[i, 0]), min(high, box[i, 1])

    sample_box = box.copy()
    sample_box[log_scale] = np.log(box[log_scale])
    local = generate_lhs_starts(sample_box, n_local, seed)
    local[:, log_scale] = np.exp(local[:, log_scale])
    starts[-n_local:] = np.clip(local, box[:, 0], box[:, 1])  # exp(log(x)) is not exactly x
    return starts


def include_custom_starts(
    generated_starts: NDArray[np.float64],
    custom_starts: list[list[float]] | NDArray[np.float64] | None,
    bounds: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Include user-provided custom starting points alongside generated starts.

    Custom starting points are prepended to the generated starts so they are
    always included (not filtered by screening).

    Parameters
    ----------
    generated_starts : NDArray[np.float64]
        Starting points generated by LHS or random sampling.
    custom_starts : list[list[float]] | NDArray[np.float64] | None
        User-provided custom starting points.
    bounds : NDArray[np.float64]
        Parameter bounds for validation.

    Returns
    -------
    NDArray[np.float64]
        Combined starting points with custom starts first.
    """
    if custom_starts is None or len(custom_starts) == 0:
        return generated_starts

    custom_array = np.asarray(custom_starts, dtype=np.float64)

    # Validate dimensions
    n_params = bounds.shape[0]
    if custom_array.ndim == 1:
        custom_array = custom_array.reshape(1, -1)

    if custom_array.shape[1] != n_params:
        logger.warning(
            f"Custom starts have wrong dimension: {custom_array.shape[1]} != {n_params}. "
            f"Ignoring custom starts."
        )
        return generated_starts

    # Validate bounds
    lower = bounds[:, 0]
    upper = bounds[:, 1]
    n_custom = len(custom_array)
    valid_mask = np.all((custom_array >= lower) & (custom_array <= upper), axis=1)
    n_valid = np.sum(valid_mask)

    if n_valid < n_custom:
        n_invalid = n_custom - n_valid
        logger.warning(
            f"{n_invalid} custom starting point(s) are outside bounds and will be skipped."
        )
        custom_array = custom_array[valid_mask]

    if len(custom_array) == 0:
        return generated_starts

    logger.info(f"Including {len(custom_array)} custom starting point(s)")

    # Prepend custom starts so they're always included
    return np.vstack([custom_array, generated_starts])


# =============================================================================
# Core Functions: Screening
# =============================================================================


def screen_starts(
    cost_func: Callable[[NDArray[np.float64]], float],
    starts: NDArray[np.float64],
    keep_fraction: float = 0.5,
    min_keep: int = 3,
    n_workers: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Pre-filter starting points by initial cost.

    Parameters
    ----------
    cost_func : Callable
        Function that computes cost (chi-squared) for a parameter vector.
    starts : NDArray[np.float64]
        Starting points as (n_starts, n_params) array.
    keep_fraction : float
        Fraction of starting points to keep (0, 1].
    min_keep : int
        Minimum number of starting points to keep.
    n_workers : int
        Number of parallel workers for cost evaluation. 0 = auto (cpu_count - 1).

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Filtered starting points and their initial costs.
    """
    n_starts = len(starts)
    if n_starts == 0:  # custom-only run: nothing generated, nothing to screen
        return starts, np.empty(0)
    n_keep = max(min_keep, int(n_starts * keep_fraction))
    n_keep = min(n_keep, n_starts)  # Don't keep more than we have

    # Evaluate initial cost for each starting point
    # Use parallel execution for faster screening (4x speedup typical)
    if n_workers == 0:
        n_workers = max(1, _available_cpus() - 1)

    # Only parallelize if we have enough starts to benefit
    if n_starts >= 4 and n_workers > 1:
        try:
            from concurrent.futures import ThreadPoolExecutor

            # Use threads since cost_func likely releases GIL (JAX/NumPy)
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                costs = np.array(list(executor.map(cost_func, starts)))
        except (RuntimeError, OSError, ValueError) as e:
            logger.warning(f"Parallel screening failed, falling back to sequential: {e}")
            costs = np.array([cost_func(start) for start in starts])
    else:
        costs = np.array([cost_func(start) for start in starts])

    # Sort by cost and keep top n_keep
    sorted_indices = np.argsort(costs)
    keep_indices = sorted_indices[:n_keep]

    filtered_starts = starts[keep_indices]
    filtered_costs = costs[keep_indices]

    logger.info(
        f"Screening: kept {n_keep}/{n_starts} starts "
        f"(best cost: {filtered_costs[0]:.4g}, worst kept: {filtered_costs[-1]:.4g})"
    )

    # Return the FULL screening cost array (not just the kept costs): callers
    # store it as screening diagnostics metadata covering every candidate start.
    # The kept starts are a separate return value.
    return filtered_starts, costs


# =============================================================================
# Core Functions: Degeneracy Detection
# =============================================================================


def detect_degeneracy(
    results: list[SingleStartResult],
    chi_sq_threshold: float = 0.1,
    param_threshold: float = 0.2,
    ranking_loss: str = "linear",
) -> tuple[bool, int, NDArray[np.int64] | None]:
    """Detect parameter degeneracy from multiple optimization results.

    Parameters
    ----------
    results : list[SingleStartResult]
        List of optimization results.
    chi_sq_threshold : float
        Maximum relative chi-squared difference to consider similar.
    param_threshold : float
        Maximum relative parameter distance to consider same basin.

    Returns
    -------
    tuple[bool, int, NDArray[np.int64] | None]
        (degeneracy_detected, n_unique_basins, basin_labels)
    """

    # Filter successful results. Under a non-linear ``ranking_loss`` the compared value is
    # the carried configured cost (an unscored start is left out), else the chi-squared.
    def _value(r: SingleStartResult) -> float:
        return r.chi_squared if ranking_loss == "linear" else _rank_key(r, ranking_loss)[1]

    if ranking_loss == "linear":
        successful = [r for r in results if r.success and not np.isnan(r.chi_squared)]
    else:
        # Scored starts only when there are any (costs and chi-squared are not comparable).
        scored = [r for r in results if r.success and _rank_key(r, ranking_loss)[0] == 0]
        unscored = [r for r in results if r.success and _rank_key(r, ranking_loss)[0] == 1]
        successful = [r for r in (scored or unscored) if np.isfinite(_value(r))]
    if len(successful) < 2:
        return False, 1, None

    # Sort by the compared value
    successful.sort(key=_value)
    best_chi_sq = _value(successful[0])

    # Cluster into basins. Labels are scattered back into a full-length array
    # indexed by each result's ORIGINAL position in ``results`` (sentinel -1 for
    # failed results and the chi-squared "other" basin), so basin_labels[i]
    # corresponds to results[i] and len(basin_labels) == len(results) — matching
    # the per-result contract documented on MultiStartResult.basin_labels.
    index_of = {id(r): i for i, r in enumerate(results)}
    basins: list[list[SingleStartResult]] = []
    labels = np.full(len(results), -1, dtype=np.int64)

    for r in successful:
        orig_i = index_of[id(r)]
        # Check chi-squared similarity
        chi_sq_diff = abs(_value(r) - best_chi_sq) / (best_chi_sq + 1e-10)
        if chi_sq_diff > chi_sq_threshold:
            # Not similar enough, leave in the "other" basin (-1)
            continue

        # Check parameter distance to existing basins
        r_params = r.final_params
        found_basin = False

        for basin_idx, basin in enumerate(basins):
            basin_center = basin[0].final_params
            param_dist = np.linalg.norm(r_params - basin_center) / (
                np.linalg.norm(basin_center) + 1e-10
            )
            if param_dist < param_threshold:
                basin.append(r)
                labels[orig_i] = basin_idx
                found_basin = True
                break

        if not found_basin:
            basins.append([r])
            labels[orig_i] = len(basins) - 1

    n_unique_basins = len(basins)
    degeneracy_detected = n_unique_basins > 1

    if degeneracy_detected:
        logger.warning(
            f"Parameter degeneracy detected: {n_unique_basins} distinct basins "
            f"with similar chi-squared values"
        )

    return degeneracy_detected, n_unique_basins, labels


# =============================================================================
# Core Functions: Parallel Execution
# =============================================================================


def _available_cpus(default: int = 1) -> int:
    """Return the CPUs this process may run on (affinity-aware), else ``default``."""
    from xpcsjax.device.cpu import _allowed_cpu_count

    return _allowed_cpu_count(os.cpu_count() or default)


def get_n_workers(config: MultiStartConfig, n_starts: int) -> int:
    """Determine number of parallel workers.

    Parameters
    ----------
    config : MultiStartConfig
        Multi-start configuration.
    n_starts : int
        Number of starting points.

    Returns
    -------
    int
        Number of workers to use.
    """
    if config.n_workers > 0:
        n_workers = config.n_workers
    else:
        n_workers = _available_cpus(4)

    # Don't use more workers than starts
    n_workers = min(n_workers, n_starts)

    logger.debug(f"Using {n_workers} parallel workers for {n_starts} starts")
    return n_workers


def _run_sequential(
    optimize_func: Callable[[int, NDArray[np.float64]], SingleStartResult],
    starts: NDArray[np.float64],
) -> list[SingleStartResult]:
    """Run optimizations sequentially."""
    results: list[SingleStartResult] = []
    for idx, start in enumerate(starts):
        try:
            result = optimize_func(idx, start)
            results.append(result)
        except (InstrumentSettingsError, AntiDegeneracyConfigError):
            raise  # a configuration error, not a bad start: every start would fail the same way
        except (ValueError, RuntimeError, OSError) as e:
            logger.warning(f"Start {idx} failed: {e}")
            results.append(
                SingleStartResult(
                    start_idx=idx,
                    initial_params=start,
                    final_params=start,
                    chi_squared=np.inf,
                    success=False,
                    message=str(e),
                )
            )
    return results


def _is_pickle_error(error_msg: str) -> bool:
    """Check if an error message indicates a pickle/serialization issue."""
    pickle_indicators = [
        "pickle",
        "local object",
        "can't get local",
        "cannot serialize",
        "attributeerror",
    ]
    error_lower = error_msg.lower()
    return any(indicator in error_lower for indicator in pickle_indicators)


# =============================================================================
# Main Orchestration Function
# =============================================================================


def run_multistart_nlsq(
    data: dict[str, Any],
    bounds: NDArray[np.float64],
    config: MultiStartConfig,
    single_fit_func: Callable[[dict[str, Any], NDArray[np.float64]], SingleStartResult],
    cost_func: Callable[[NDArray[np.float64]], float] | None = None,
    custom_starts: list[list[float]] | NDArray[np.float64] | None = None,
    refine_func: (
        Callable[[dict[str, Any], NDArray[np.float64], float], SingleStartResult] | None
    ) = None,
    param_names: list[str] | None = None,
) -> MultiStartResult:
    """Run multi-start NLSQ optimization with FULL strategy.

    NOTE: Only FULL strategy is supported. Subsampling is explicitly NOT used
    per project requirements - numerical precision takes priority over speed.

    Parameters
    ----------
    data : dict
        XPCS data dictionary.
    bounds : NDArray[np.float64]
        Parameter bounds as (n_params, 2) array.
    config : MultiStartConfig
        Multi-start configuration.
    single_fit_func : Callable
        Function that runs a single NLSQ fit.
        Signature: (data, initial_params) -> SingleStartResult
    cost_func : Callable, optional
        Function that computes cost for screening.
        Signature: (params) -> float
    custom_starts : list[list[float]] | NDArray, optional
        User-provided custom starting points (overrides config.custom_starts).
    refine_func : Callable, optional
        Optional refinement fit used by the PHASE 5 top-K polish. Signature:
        ``(data, params, ftol) -> SingleStartResult``. When supplied and
        ``config.refine_top_k > 0``, the best ``refine_top_k`` results are
        re-fit (warm-started from their parameters) with ``config.refinement_ftol``
        and the better of {original, refined} is kept per start (keep-better, so
        the outcome is never worse). When ``None`` (the default) no refinement
        runs and behavior is unchanged.
    param_names : list[str], optional
        Registry name of each row of ``bounds``. Needed by ``mixed_latin_hypercube`` only, which
        draws half of the starts near the first custom start.

    Returns
    -------
    MultiStartResult
        Aggregated results from all starting points.
    """
    start_time = time.perf_counter()

    # Log configuration
    logger.info("=" * 60)
    logger.info("MULTI-START NLSQ OPTIMIZATION")
    logger.info("=" * 60)
    logger.info(
        f"Configuration: n_starts={config.n_starts}, "
        f"sampling={config.sampling_strategy}, seed={config.seed}"
    )
    logger.info(
        f"Options: screening={'ON' if config.use_screening else 'OFF'}, "
        f"keep_fraction={config.screen_keep_fraction:.0%}, "
        f"n_workers={config.n_workers if config.n_workers > 0 else 'auto'}"
    )

    # Check for zero-volume bounds (all parameters fixed)
    if check_zero_volume_bounds(bounds):
        logger.warning(
            "Parameter bounds have zero volume (all lower == upper). "
            "Falling back to single-start at bounds center."
        )
        center = (bounds[:, 0] + bounds[:, 1]) / 2
        result = single_fit_func(data, center)
        result.start_idx = 0
        result.initial_params = center
        # The same eligibility as the ranking below: no finite configured cost, no success.
        eligible = _eligible(result, config.ranking_loss)
        if result.success and not eligible:
            if config.raise_on_total_failure:
                raise RuntimeError(
                    "The multi-start fit has no finite configured-loss cost; no converged "
                    "result is available (raise_on_total_failure=True)."
                )
            result = _failed(result, "no finite configured-loss cost")
        elif (
            not eligible
            and config.raise_on_total_failure
            and config.ranking_loss != "linear"
            and not any(a.startswith(DROPPED_CHUNKS_NOTE) for a in result.recovery_actions)
        ):
            # as the ranking below: a failed start with no dropped-chunk note is a total failure
            raise RuntimeError(
                "The multi-start fit failed; no converged result is available "
                "(raise_on_total_failure=True)."
            )

        return MultiStartResult(
            best=result,
            all_results=[result],
            config=config,
            strategy_used="single_start_fallback",
            n_successful=1 if eligible else 0,
            n_unique_basins=1,
            degeneracy_detected=False,
            total_wall_time=time.perf_counter() - start_time,
        )

    # Determine dataset size from data arrays (not just phi array length)
    n_points = _get_dataset_size(data)
    n_params = bounds.shape[0]

    # Log dataset and parameter info
    logger.info(f"Dataset: {n_points:,} total data points")
    logger.info(f"Parameters: {n_params} free parameters")
    logger.debug(f"Parameter bounds:\n{bounds}")

    # Always use FULL strategy - no subsampling
    logger.info("Strategy: FULL (all starting points run complete optimization)")

    # Validate n_starts for LHS
    validate_n_starts_for_lhs(config.n_starts, n_params)

    custom = custom_starts if custom_starts is not None else config.custom_starts

    # Generate starting points
    logger.info("-" * 40)
    logger.info("PHASE 1: Generating starting points")
    logger.info("-" * 40)
    if config.n_starts < 1:
        # Only custom starts can run; the samplers reject an empty request.
        if custom is None or len(custom) == 0:
            raise ValueError(
                f"Multi-start needs at least one starting point: n_starts={config.n_starts} "
                "and no custom starts were given."
            )
        starts = np.empty((0, n_params))
    elif config.sampling_strategy == "latin_hypercube":
        logger.info(f"Using Latin Hypercube Sampling (n={config.n_starts}, seed={config.seed})")
        starts = generate_lhs_starts(bounds, config.n_starts, config.seed)
    elif config.sampling_strategy == MIXED_LATIN_HYPERCUBE:
        if param_names is None:
            raise ValueError(f"sampling_strategy {MIXED_LATIN_HYPERCUBE!r} needs param_names.")
        logger.info(
            f"Using Latin Hypercube Sampling, half near the configured values "
            f"(n={config.n_starts}, seed={config.seed})"
        )
        configured = (
            None if custom is None or len(custom) == 0 else np.asarray(custom[0], dtype=float)
        )
        if configured is None or not np.all(
            (configured >= bounds[:, 0]) & (configured <= bounds[:, 1])
        ):
            logger.warning(
                f"{MIXED_LATIN_HYPERCUBE}: no configured initial values inside the bounds; "
                "spreading all starts over the bounds."
            )
            starts = generate_lhs_starts(bounds, config.n_starts, config.seed)
        else:
            starts = generate_mixed_starts(
                bounds, config.n_starts, config.seed, configured, param_names
            )
        if config.use_screening and cost_func is not None:
            logger.warning(
                "multi_start.use_screening keeps the starts nearest the middle of the bounds, so "
                f"it can drop the ones {MIXED_LATIN_HYPERCUBE} draws near the configured values."
            )
    else:
        logger.info(f"Using random uniform sampling (n={config.n_starts}, seed={config.seed})")
        starts = generate_random_starts(bounds, config.n_starts, config.seed)
    logger.info(f"Generated {len(starts)} starting points")

    # Screening phase (optional) — screen the GENERATED starts only. Custom
    # starts are added afterwards so they are never filtered by screening,
    # honouring include_custom_starts' documented "always included" guarantee.
    screening_costs = None
    if config.use_screening and cost_func is not None:
        logger.info("-" * 40)
        logger.info("PHASE 2: Screening starting points")
        logger.info("-" * 40)
        n_before_screen = len(starts)
        starts, screening_costs = screen_starts(
            cost_func, starts, config.screen_keep_fraction, n_workers=config.n_workers
        )
        n_filtered = n_before_screen - len(starts)
        logger.info(f"Screening filtered {n_filtered} starts, keeping {len(starts)}")
    else:
        logger.debug("Screening disabled, proceeding with all starting points")

    # Include custom starting points (from argument or config) after screening.
    n_before = len(starts)
    starts = include_custom_starts(starts, custom, bounds)
    n_added = len(starts) - n_before
    if len(starts) == 0:
        raise ValueError(
            f"Multi-start has no valid starting point: n_starts={config.n_starts} and every "
            "custom start was rejected (wrong dimension or outside the bounds)."
        )
    if n_added > 0:
        logger.info(f"Added {n_added} custom starting point(s), total: {len(starts)}")

    # Get worker count
    n_workers = get_n_workers(config, len(starts))
    cpu_count = _available_cpus()

    # Execute FULL strategy (N complete fits)
    logger.info("-" * 40)
    logger.info("PHASE 3: Running optimizations")
    logger.info("-" * 40)
    logger.info(
        f"Starting {len(starts)} optimizations with "
        f"{n_workers} worker(s) (CPUs available: {cpu_count})"
    )
    if n_points > _MAX_POINTS_FOR_PARALLEL:
        logger.info(
            f"Note: Large dataset ({n_points:,} > {_MAX_POINTS_FOR_PARALLEL:,}), "
            f"forcing sequential execution to avoid serialization overhead"
        )

    results = _run_full_strategy(
        data,
        starts,
        single_fit_func,
        n_workers,
        enable_progress_bar=config.enable_progress_bar,
        verbose=config.verbose,
    )

    # Find best result
    logger.info("-" * 40)
    logger.info("PHASE 4: Analyzing results")
    logger.info("-" * 40)

    # Under a non-linear loss a start that claims success with a non-finite configured cost is
    # not eligible: it never wins. A start with no cost at all is unscored: it ranks after every
    # scored start (``linear`` keeps ``r.success`` and the chi-squared order).
    rank_loss = config.ranking_loss
    successful = [r for r in results if _eligible(r, rank_loss)]
    failed = [r for r in results if not _eligible(r, rank_loss)]

    if not successful:
        logger.error("All multi-start optimizations failed!")
        for r in failed[:5]:  # Show first 5 failures
            logger.error(f"  Start {r.start_idx}: {r.message}")
        if len(failed) > 5:
            logger.error(f"  ... and {len(failed) - 5} more failures")

        # A start that only dropped chunks is reported, not raised. Under ``linear`` it is
        # returned ahead of a failed one so the result carries the flag; under another loss
        # every start is ranked, so a dropped-chunk start never displaces a complete one with a
        # FINITE configured-loss cost (a complete start with an infinite cost, e.g. one that
        # raised, can still rank behind it).
        dropped = [
            r for r in results if any(a.startswith(DROPPED_CHUNKS_NOTE) for a in r.recovery_actions)
        ]
        if config.raise_on_total_failure and not dropped:
            raise RuntimeError(
                f"All {len(results)} multi-start optimizations failed; no "
                "converged result is available (raise_on_total_failure=True)."
            )

        best = (
            min(
                (dropped or results) if rank_loss == "linear" else results,
                key=lambda r: _rank_key(r, rank_loss),
            )
            if results
            else SingleStartResult(
                start_idx=0,
                initial_params=starts[0],
                final_params=starts[0],
                chi_squared=np.inf,
                success=False,
                message="All optimizations failed",
            )
        )
        if best.success:  # claimed success without a finite configured cost: publish it failed
            best = _failed(best, "no finite configured-loss cost")
    else:
        best = min(successful, key=lambda r: _rank_key(r, rank_loss))
        if rank_loss != "linear" and all(r.data_cost is None for r in successful):
            logger.warning(
                "Multi-start under loss=%r: no start reported a configured-loss cost (its route "
                "is not loss-aware yet), so the winner is chosen by chi-squared.",
                rank_loss,
            )
        logger.info(f"Successful optimizations: {len(successful)}/{len(results)}")
        if failed:
            logger.warning(f"Failed optimizations: {len(failed)}")
            for r in failed:
                logger.debug(f"  Start {r.start_idx} failed: {r.message}")

    # PHASE 5: optional top-K refinement (opt-in via refine_func). Re-fit the
    # best refine_top_k successful results with the tighter refinement_ftol and
    # keep the better of {original, refined} per start. No-op when refine_func is
    # None (the default for all current callers), so existing fits are unchanged.
    if refine_func is not None and config.refine_top_k > 0 and successful:
        logger.info("-" * 40)
        logger.info(
            "PHASE 5: Refining top %d result(s) (ftol=%.1e)",
            config.refine_top_k,
            config.refinement_ftol,
        )
        logger.info("-" * 40)
        success_idx = [i for i, r in enumerate(results) if _eligible(r, rank_loss)]
        success_idx.sort(key=lambda i: _rank_key(results[i], rank_loss))
        n_improved = 0
        for i in success_idx[: config.refine_top_k]:
            original = results[i]
            try:
                refined = refine_func(
                    data,
                    np.asarray(original.final_params, dtype=np.float64),
                    config.refinement_ftol,
                )
            except (ValueError, RuntimeError, TypeError, FloatingPointError) as exc:
                logger.debug("Refinement failed for start %d: %s", original.start_idx, exc)
                continue
            # keep-better: adopt the refined fit only when it strictly improves.
            if (
                refined is not None
                and _eligible(refined, rank_loss)
                and _rank_key(refined, rank_loss) < _rank_key(original, rank_loss)
            ):
                refined.start_idx = original.start_idx
                refined.initial_params = original.initial_params
                results[i] = refined
                n_improved += 1
        logger.info("PHASE 5: %d/%d refined result(s) improved", n_improved, config.refine_top_k)
        successful = [r for r in results if _eligible(r, rank_loss)]
        if successful:
            best = min(successful, key=lambda r: _rank_key(r, rank_loss))

    # Degeneracy detection
    degeneracy_detected, n_unique_basins, basin_labels = detect_degeneracy(
        results, config.degeneracy_threshold, ranking_loss=rank_loss
    )

    total_time = time.perf_counter() - start_time

    # Final summary
    logger.info("=" * 60)
    logger.info("MULTI-START OPTIMIZATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Best result: chi2={best.chi_squared:.6e} (start {best.start_idx})")
    logger.info(f"Best reduced chi2: {best.reduced_chi_squared:.6f}")
    logger.info(f"Unique basins found: {n_unique_basins}")
    if degeneracy_detected:
        logger.warning(f"DEGENERACY DETECTED: {n_unique_basins} distinct minima with similar chi2")
    logger.info(f"Total wall time: {total_time:.1f}s")
    logger.info("=" * 60)

    return MultiStartResult(
        best=best,
        all_results=results,
        config=config,
        strategy_used="full",
        n_successful=len(successful),
        n_unique_basins=n_unique_basins,
        degeneracy_detected=degeneracy_detected,
        total_wall_time=total_time,
        screening_costs=screening_costs,
        basin_labels=basin_labels,
    )


# =============================================================================
# Strategy Implementation
# =============================================================================


class _OptimizeWorker:
    """Picklable worker class for parallel optimization.

    This class wraps the single_fit_func and data, making them picklable
    for use with ProcessPoolExecutor. Unlike nested closures, class instances
    with __call__ can be pickled as long as their attributes are picklable.
    """

    def __init__(
        self,
        data: dict[str, Any],
        single_fit_func: Callable[[dict[str, Any], NDArray[np.float64]], SingleStartResult],
    ) -> None:
        self.data = data
        self.single_fit_func = single_fit_func

    def __call__(self, idx: int, start: NDArray[np.float64]) -> SingleStartResult:
        """Run optimization for a single starting point."""
        start_time = time.perf_counter()
        result = self.single_fit_func(self.data, start)
        result.start_idx = idx
        # single_fit_func records the full-length start (fixed slots restored);
        # overwriting it with the optimizer-space `start` dropped those slots.
        result.wall_time = time.perf_counter() - start_time
        return result


def _pool_worker_init_concurrency(n_workers: int) -> None:
    """ProcessPool ``initializer``: advertise the pool size to the memory budgeter.

    Each multistart worker runs a *full* fit, which re-selects its NLSQ strategy
    via ``select_nlsq_strategy`` -> ``get_adaptive_memory_threshold``. Without this
    each of N workers would budget the whole box and overcommit RAM N-fold (the
    production twin of the pytest-xdist OOM). Setting ``XPCSJAX_FIT_CONCURRENCY``
    in the child (a top-level, picklable function as ProcessPoolExecutor requires)
    makes each worker's budget ``available * fraction / N``.
    """
    from xpcsjax.optimization.nlsq.memory import set_fit_concurrency_env

    # The parent binds OpenMP at concurrency 1 and spawned workers inherit it;
    # N workers pinned to the same cores would serialize. Mirrors parallel_accumulator.
    os.environ.pop("OMP_PROC_BIND", None)
    os.environ.pop("OMP_PLACES", None)
    set_fit_concurrency_env(n_workers)


def _run_start_safely(
    idx: int,
    start: NDArray[np.float64],
    optimize_func: Callable[[int, NDArray[np.float64]], SingleStartResult],
    progress: MultiStartProgressTracker,
) -> SingleStartResult:
    """Run one start, update ``progress``, and never raise.

    Shared by the sequential branch of :func:`_run_full_strategy` and the
    sequential-fallback branch of :func:`_run_parallel_with_progress` (used to
    be two copies of this try/except/progress-update block). On
    ``ValueError``/``RuntimeError``/``OSError`` synthesizes a failed
    :class:`SingleStartResult` (``chi_squared=inf``, ``success=False``) rather
    than propagating, so one bad start never aborts the rest of the multistart
    sweep.
    """
    try:
        result = optimize_func(idx, start)
        progress.update(
            start_idx=idx,
            success=result.success,
            chi_squared=result.chi_squared,
            message=result.message,
            wall_time=result.wall_time,
        )
        return result
    except (InstrumentSettingsError, AntiDegeneracyConfigError):
        raise  # a configuration error, not a bad start: every start would fail the same way
    except (ValueError, RuntimeError, OSError) as e:
        logger.debug(f"Optimization {idx + 1} raised exception: {e}")
        failed_result = SingleStartResult(
            start_idx=idx,
            initial_params=start,
            final_params=start,
            chi_squared=np.inf,
            success=False,
            message=str(e),
        )
        progress.update(
            start_idx=idx,
            success=False,
            chi_squared=np.inf,
            message=str(e),
        )
        return failed_result


def _run_full_strategy(
    data: dict[str, Any],
    starts: NDArray[np.float64],
    single_fit_func: Callable[[dict[str, Any], NDArray[np.float64]], SingleStartResult],
    n_workers: int,
    enable_progress_bar: bool = True,
    verbose: int = 1,
) -> list[SingleStartResult]:
    """Full multi-start: run N complete fits in parallel.

    This is the ONLY supported strategy. No subsampling is performed.

    For large datasets (>500K points), sequential execution is used to avoid
    memory/serialization overhead from sending data to worker processes.

    Parameters
    ----------
    data : dict
        XPCS data dictionary.
    starts : NDArray
        Starting points as (n_starts, n_params) array.
    single_fit_func : Callable
        Function to run single NLSQ fit.
    n_workers : int
        Number of parallel workers.
    enable_progress_bar : bool
        Whether to show progress bar.
    verbose : int
        Verbosity level.

    Returns
    -------
    list[SingleStartResult]
        Results from all starting points.
    """
    n_starts = len(starts)
    execution_mode = "parallel"

    # Check dataset size - force sequential for large datasets
    # Parallel execution with large data causes serialization overhead and hangs
    n_points = _get_dataset_size(data)
    if n_points > _MAX_POINTS_FOR_PARALLEL and n_workers > 1:
        # Note: The caller (run_multistart_nlsq) already logs this decision
        n_workers = 1
        execution_mode = "sequential (large dataset)"
    elif n_workers == 1:
        execution_mode = "sequential"

    logger.debug(f"Execution mode: {execution_mode}, workers: {n_workers}")

    # Use a picklable worker class instead of a closure
    worker = _OptimizeWorker(data, single_fit_func)

    # Sequential mode with progress tracking
    if n_workers == 1:
        logger.info(f"Running {n_starts} optimizations sequentially")
        results: list[SingleStartResult] = []
        with MultiStartProgressTracker(
            n_starts=n_starts,
            enable_progress_bar=enable_progress_bar,
            verbose=verbose,
        ) as progress:
            for idx, start in enumerate(starts):
                logger.debug(f"Starting optimization {idx + 1}/{n_starts}")
                results.append(_run_start_safely(idx, start, worker, progress))
        return results

    # Parallel mode - progress bar updated as results complete
    logger.info(f"Running {n_starts} optimizations in parallel with {n_workers} workers")
    with MultiStartProgressTracker(
        n_starts=n_starts,
        enable_progress_bar=enable_progress_bar,
        verbose=verbose,
    ) as progress:
        return _run_parallel_with_progress(worker, starts, n_workers, progress)


def _kill_stalled_pool(executor: ProcessPoolExecutor) -> None:
    """Kill a timed-out pool so its starts do not run beside the sequential rerun."""
    if hasattr(executor, "kill_workers"):  # Python 3.14+
        executor.kill_workers()
        return
    # shortcut: 3.12/3.13 have no public kill API; drop this when 3.14 is the floor.
    workers = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for worker in workers:
        worker.kill()


def _run_parallel_with_progress(
    optimize_func: Callable[[int, NDArray[np.float64]], SingleStartResult],
    starts: NDArray[np.float64],
    n_workers: int,
    progress: MultiStartProgressTracker,
) -> list[SingleStartResult]:
    """Run optimizations in parallel with progress tracking.

    Uses 'spawn' multiprocessing context to avoid JAX JIT compilation deadlocks.
    Falls back to sequential execution if parallel execution fails or hangs.

    Parameters
    ----------
    optimize_func : Callable
        Function that takes (start_idx, initial_params) and returns SingleStartResult.
    starts : NDArray[np.float64]
        Starting points as (n_starts, n_params) array.
    n_workers : int
        Number of parallel workers.
    progress : MultiStartProgressTracker
        Progress tracker to update.

    Returns
    -------
    list[SingleStartResult]
        Results from all starting points.
    """
    results: list[SingleStartResult] = []
    fallback_to_sequential = False
    fallback_reason = ""

    # Use 'spawn' context to avoid JAX/XLA deadlocks
    # 'fork' can cause issues with JAX's XLA compilation locks
    mp_context = multiprocessing.get_context("spawn")

    try:
        logger.info(
            f"Launching parallel execution: {n_workers} workers, {len(starts)} tasks, spawn context"
        )
        logger.debug(f"Worker timeout: {_WORKER_TIMEOUT}s per round of {n_workers} starts")

        parallel_start_time = time.perf_counter()

        # NOTE: deliberately NOT a `with ProcessPoolExecutor(...) as executor:`
        # block. ProcessPoolExecutor.__exit__() unconditionally calls
        # shutdown(wait=True), which blocks until every worker process (even
        # a hung one) actually exits -- defeating the whole point of _WORKER_TIMEOUT if a
        # worker hangs/deadlocks. Instead we shut down explicitly on every
        # path: wait=True only on the clean-completion path below; timeouts
        # kill the workers, and other error paths use wait=False so the
        # sequential fallback can start without waiting.
        executor = ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp_context,
            initializer=_pool_worker_init_concurrency,
            initargs=(n_workers,),
        )
        futures = {
            executor.submit(optimize_func, idx, start): idx for idx, start in enumerate(starts)
        }
        logger.debug(f"Submitted {len(futures)} tasks to executor")

        # Track completion with timeout
        completed_count = 0
        total_count = len(futures)

        # One deadline for the whole batch: starts run in rounds of n_workers.
        batch_timeout = _WORKER_TIMEOUT * -(-len(starts) // n_workers)
        for future in as_completed(futures, timeout=batch_timeout):
            idx = futures[future]
            try:
                # Timeout for individual result retrieval
                result = future.result(timeout=60)
                results.append(result)
                completed_count += 1
                progress.update(
                    start_idx=idx,
                    success=result.success,
                    chi_squared=result.chi_squared,
                    message=result.message,
                    wall_time=result.wall_time,
                )
                logger.debug(
                    f"Worker {idx} completed: chi2={result.chi_squared:.4e}, "
                    f"time={result.wall_time:.1f}s ({completed_count}/{total_count})"
                )
            except TimeoutError:
                logger.warning(f"Worker {idx} timed out after 60s waiting for result")
                logger.info("Falling back to sequential execution")
                fallback_to_sequential = True
                fallback_reason = f"Worker {idx} timeout"
                _kill_stalled_pool(executor)
                break
            except (InstrumentSettingsError, AntiDegeneracyConfigError):
                raise  # re-raised below the pool; see the outer handler
            except BrokenProcessPool as e:
                # A dead worker (OOM-kill, failed init) breaks every pending future; rerun the
                # unfinished starts sequentially instead of recording them as failures.
                logger.warning(f"Process pool broke: {e}")
                logger.info("Falling back to sequential execution")
                fallback_to_sequential = True
                fallback_reason = f"Broken process pool: {str(e)[:100]}"
                _kill_stalled_pool(executor)
                break
            except (
                ValueError,
                RuntimeError,
                TypeError,
                OSError,
                AttributeError,
                pickle.PicklingError,
            ) as e:
                error_msg = str(e)
                if _is_pickle_error(error_msg):
                    fallback_to_sequential = True
                    fallback_reason = f"Pickle error: {error_msg[:100]}"
                    logger.warning(f"Pickle/serialization error detected: {e}")
                    logger.info("Falling back to sequential execution")
                    # Kill running workers too: they must not compete with the
                    # sequential rerun for CPU and RAM.
                    _kill_stalled_pool(executor)
                    break
                # Non-fatal error for this worker
                logger.warning(f"Worker {idx} failed: {e}")
                failed_result = SingleStartResult(
                    start_idx=idx,
                    initial_params=starts[idx],
                    final_params=starts[idx],
                    chi_squared=np.inf,
                    success=False,
                    message=str(e),
                )
                results.append(failed_result)
                completed_count += 1
                progress.update(
                    start_idx=idx,
                    success=False,
                    chi_squared=np.inf,
                    message=str(e),
                )

        if not fallback_to_sequential:
            executor.shutdown(wait=True)
            parallel_time = time.perf_counter() - parallel_start_time
            logger.info(
                f"Parallel execution complete: {completed_count}/{total_count} tasks "
                f"in {parallel_time:.1f}s"
            )

    except TimeoutError:
        logger.warning(
            f"Parallel execution timed out (batch deadline, {_WORKER_TIMEOUT}s per round)"
        )
        logger.info("Falling back to sequential execution")
        fallback_to_sequential = True
        fallback_reason = "Overall timeout"
        # as_completed() itself timed out waiting for the next future -- kill
        # the pool without blocking (see NOTE above); `executor` may be
        # undefined if construction/submission itself is what raised.
        if "executor" in locals():
            _kill_stalled_pool(executor)

    except (InstrumentSettingsError, AntiDegeneracyConfigError):
        # A missing or invalid instrument setting is not an executor failure: the sequential
        # fallback would only hit it again. Starts already running in spawn workers would
        # otherwise run to completion, so kill them before propagating.
        if "executor" in locals():
            _kill_stalled_pool(executor)
        raise
    except (
        ValueError,
        RuntimeError,
        TypeError,
        OSError,
        AttributeError,
        pickle.PicklingError,
    ) as e:
        error_msg = str(e)
        if _is_pickle_error(error_msg):
            fallback_to_sequential = True
            fallback_reason = f"Pickle error: {error_msg[:100]}"
            logger.warning(f"ProcessPoolExecutor pickle error: {e}")
        else:
            fallback_to_sequential = True
            fallback_reason = f"Executor error: {error_msg[:100]}"
            logger.warning(f"ProcessPoolExecutor failed: {e}")
        logger.info("Falling back to sequential execution")
        if "executor" in locals():
            _kill_stalled_pool(executor)

    finally:
        # Safety net for any exception type NOT in the two except tuples above
        # (e.g. pickle.PicklingError, MemoryError, a bug inside optimize_func
        # raising some other type) -- without this, such an exception
        # propagates with `executor` never shut down, leaking worker
        # processes. Executor.shutdown() is documented idempotent, so this
        # is a harmless no-op on every path that already shut it down above.
        if "executor" in locals():
            executor.shutdown(wait=False, cancel_futures=True)

    # If parallel failed, fall back to sequential
    if fallback_to_sequential:
        logger.info(f"Sequential fallback reason: {fallback_reason}")
        # Preserve results already collected in parallel; only re-run the starts
        # that have no result yet. A single worker stall should not discard every
        # completed fit and recompute all of them.
        done_idxs = {r.start_idx for r in results}
        remaining = [(idx, start) for idx, start in enumerate(starts) if idx not in done_idxs]
        logger.info(
            f"Running {len(remaining)} remaining optimization(s) sequentially "
            f"({len(done_idxs)} already completed in parallel)"
        )
        for idx, start in remaining:
            logger.debug(f"Starting sequential optimization for start {idx}")
            results.append(_run_start_safely(idx, start, optimize_func, progress))

    # Sort by start_idx for consistent ordering
    results.sort(key=lambda r: r.start_idx)
    return results
