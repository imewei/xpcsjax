"""NLSQ (non-linear least squares) optimization subpackage for xpcsjax.

Houses the entire NLSQ curve-fitting stack and exposes
:func:`fit_nlsq`, the single-entry public wrapper that fits both the
homodyne and heterodyne physics models.

The package owns the fit *strategy* (memory-aware routing, the anti-degeneracy
defense layers, CMA-ES / LHS-multistart global escapes, bounds and parameter
transforms, angle-stratified chunking) while delegating the trust-region solve
and JIT cache to the upstream ``nlsq`` library. xpcsjax calls ``nlsq``'s
``curve_fit()`` / ``CurveFit`` directly rather than its higher-level ``fit()``
API, and routes memory itself via :func:`select_nlsq_strategy` instead of
``nlsq``'s ``MemoryBudgetSelector``.

Notes
-----
Module map:

- ``core.py`` — :func:`fit_nlsq_jax` (homodyne entry point) and ``NLSQResult``.
- ``wrapper.py`` — ``NLSQWrapper`` adapter (legacy).
- ``adapter.py`` — ``NLSQAdapter`` over ``nlsq``'s ``CurveFit`` for JIT caching.
- ``memory.py`` — memory estimation and :func:`select_nlsq_strategy`.
- ``parameter_utils.py`` — parameter labelling, per-angle init, Jacobian stats.
- ``results.py`` — :class:`~results.OptimizationResult` and result dataclasses.
- ``transforms.py`` — parameter transformation utilities.
- ``data_prep.py`` — data validation and per-angle parameter expansion.
- ``result_builder.py`` — result assembly and quality-metric computation.
- ``fit_computation.py`` — theoretical-fit and parameter-extraction helpers.
- ``multistart.py`` — LHS multistart global optimization (no subsampling).
- ``anti_degeneracy_controller.py`` — the 5-layer anti-degeneracy controller.
- ``cmaes_wrapper.py`` — CMA-ES global-optimization escape.
- ``heterodyne_*`` — the ``two_component`` model fit orchestration.
- ``strategies/`` — chunking, stratified residual functions, sequential
  per-angle optimization, and strategy-pattern executors.
"""

# =============================================================================
# NLSQ Package Imports
# Core curve fitting API with CurveFit class for JIT caching
# =============================================================================

# Core NLSQ imports (always available)
try:
    from nlsq import CurveFit, curve_fit

    NLSQ_CURVEFIT_AVAILABLE = True
except ImportError:
    CurveFit = None  # type: ignore[assignment, misc]
    curve_fit = None  # type: ignore[assignment]
    NLSQ_CURVEFIT_AVAILABLE = False

# OptimizationGoal is still available in NLSQ (FAST, ROBUST, QUALITY, etc.)
try:
    from nlsq.core.workflow import OptimizationGoal

    NLSQ_GOAL_AVAILABLE = True
except ImportError:
    OptimizationGoal = None  # type: ignore[misc, assignment]
    NLSQ_GOAL_AVAILABLE = False

# Global optimization (NLSQ)
try:
    from nlsq.global_optimization import (
        GlobalOptimizationConfig,
        MultiStartOrchestrator,
    )

    NLSQ_GLOBAL_OPT_AVAILABLE = True
except ImportError:
    GlobalOptimizationConfig = None  # type: ignore[misc, assignment]
    MultiStartOrchestrator = None  # type: ignore[misc, assignment]
    NLSQ_GLOBAL_OPT_AVAILABLE = False

# CMA-ES Global Optimization (NLSQ)
# Requires evosax for JAX-accelerated evolution strategies
try:
    from nlsq.global_optimization import (
        CMAES_PRESETS,
        CMAESConfig,
        CMAESDiagnostics,
        CMAESOptimizer,
        MethodSelector,
        auto_configure_cmaes_memory,
        compute_default_popsize,
        estimate_cmaes_memory_gb,
        is_evosax_available,
    )

    # Check if evosax is actually installed
    NLSQ_CMAES_AVAILABLE = is_evosax_available()
except ImportError:
    CMAES_PRESETS = None  # type: ignore[assignment]
    CMAESConfig = None  # type: ignore[misc, assignment]
    CMAESDiagnostics = None  # type: ignore[misc, assignment]
    CMAESOptimizer = None
    MethodSelector = None
    auto_configure_cmaes_memory = None  # type: ignore[assignment]
    compute_default_popsize = None  # type: ignore[assignment]
    estimate_cmaes_memory_gb = None  # type: ignore[assignment]
    is_evosax_available = None  # type: ignore[assignment]
    NLSQ_CMAES_AVAILABLE = False

# Stability and recovery (NLSQ)
try:
    from nlsq.stability import (
        NumericalStabilityGuard,
    )
    from nlsq.stability import (
        OptimizationRecovery as NLSQOptimizationRecovery,
    )

    NLSQ_STABILITY_AVAILABLE = True
except ImportError:
    NumericalStabilityGuard = None  # type: ignore[misc, assignment]
    NLSQOptimizationRecovery = None  # type: ignore[misc, assignment]
    NLSQ_STABILITY_AVAILABLE = False

# Caching and memory management (NLSQ)
try:
    from nlsq.caching import MemoryManager as NLSQMemoryManager
    from nlsq.caching import get_memory_manager

    NLSQ_CACHING_AVAILABLE = True
except ImportError:
    NLSQMemoryManager = None  # type: ignore[misc, assignment]
    get_memory_manager = None  # type: ignore[assignment]
    NLSQ_CACHING_AVAILABLE = False

# Result types (NLSQ)
try:
    from nlsq.result import CurveFitResult

    NLSQ_RESULT_AVAILABLE = True
except ImportError:
    CurveFitResult = None  # type: ignore[misc, assignment]
    NLSQ_RESULT_AVAILABLE = False

# Streaming optimizer (NLSQ)
try:
    from nlsq import AdaptiveHybridStreamingOptimizer, HybridStreamingConfig

    NLSQ_STREAMING_AVAILABLE = True
except ImportError:
    AdaptiveHybridStreamingOptimizer = None
    HybridStreamingConfig = None
    NLSQ_STREAMING_AVAILABLE = False

# =============================================================================
# xpcsjax NLSQ Module Imports
# =============================================================================

# NLSQAdapter using CurveFit class
from xpcsjax.optimization.nlsq.adapter import (
    AdapterConfig,
    NLSQAdapter,
    clear_model_cache,
    get_adapter,
    get_cache_stats,
    get_or_create_model,
    is_adapter_available,
)

# Architecture refactoring: NLSQAdapterBase
from xpcsjax.optimization.nlsq.adapter_base import NLSQAdapterBase

# Anti-degeneracy defense system
from xpcsjax.optimization.nlsq.anti_degeneracy_controller import (
    AntiDegeneracyConfig,
    AntiDegeneracyController,
)

# CMA-ES global optimization wrapper
# Note: NLSQ_CMAES_AVAILABLE from cmaes_wrapper is the canonical source
from xpcsjax.optimization.nlsq.cmaes_wrapper import (
    CMAES_AVAILABLE as NLSQ_CMAES_AVAILABLE,  # overrides global_optimization import
)
from xpcsjax.optimization.nlsq.cmaes_wrapper import (
    CMAESResult,
    CMAESWrapper,
    CMAESWrapperConfig,
    fit_with_cmaes,
)
from xpcsjax.optimization.nlsq.config import (
    HybridRecoveryConfig,
    NLSQConfig,
)
from xpcsjax.optimization.nlsq.core import (
    JAX_AVAILABLE,
    NLSQ_AVAILABLE,
    NLSQResult,
    _get_param_names,
    check_loss_name,
    fit_nlsq_cmaes,
    fit_nlsq_jax,
    fit_nlsq_multistart,
)

# New refactored modules (Dec 2025)
from xpcsjax.optimization.nlsq.data_prep import (
    ExpandedParameters,
    PreparedData,
    build_parameter_labels,
    classify_parameter_status,
    convert_bounds_to_nlsq_format,
    expand_per_angle_parameters,
    validate_bounds,
    validate_initial_params,
)
from xpcsjax.optimization.nlsq.fit_computation import (
    compute_theoretical_fits,
    extract_parameters_from_result,
    get_physical_param_count,
    normalize_analysis_mode,
)

# Memory management utilities (extracted Jan 2026)
from xpcsjax.optimization.nlsq.memory import (
    DEFAULT_MEMORY_FRACTION,
    FALLBACK_THRESHOLD_GB,
    NLSQStrategy,
    StrategyDecision,
    detect_total_system_memory,
    estimate_peak_memory_gb,
    get_adaptive_memory_threshold,
    select_nlsq_strategy,
)

# Multi-start optimization
# NOTE: Subsampling is explicitly NOT supported per project requirements.
# Numerical precision and reproducibility take priority over computational speed.
from xpcsjax.optimization.nlsq.multistart import (
    MultiStartConfig,
    MultiStartResult,
    SingleStartResult,
    check_zero_volume_bounds,
    detect_degeneracy,
    generate_lhs_starts,
    generate_mixed_starts,
    generate_random_starts,
    include_custom_starts,
    run_multistart_nlsq,
    screen_starts,
    validate_n_starts_for_lhs,
)
from xpcsjax.optimization.nlsq.parameter_index_mapper import (
    ParameterIndexMapper,
)

# Parameter utilities (extracted Jan 2026)
from xpcsjax.optimization.nlsq.parameter_utils import (
    build_parameter_labels as build_parameter_labels_utils,
)
from xpcsjax.optimization.nlsq.parameter_utils import (
    classify_parameter_status as classify_parameter_status_utils,
)
from xpcsjax.optimization.nlsq.parameter_utils import (
    compute_consistent_per_angle_init,
    compute_jacobian_stats,
    sample_xdata,
)
from xpcsjax.optimization.nlsq.result_builder import (
    QualityMetrics,
    ResultBuilder,
    compute_quality_metrics,
    compute_uncertainties,
    determine_convergence_status,
    normalize_nlsq_result,
)
from xpcsjax.optimization.nlsq.results import (
    FunctionEvaluationCounter,
    OptimizationResult,
)
from xpcsjax.optimization.nlsq.strategies.chunking import (
    StratificationDiagnostics,
    analyze_angle_distribution,
    compute_stratification_diagnostics,
    create_angle_stratified_data,
    create_angle_stratified_indices,
    estimate_stratification_memory,
    format_diagnostics_report,
    should_use_stratification,
)
from xpcsjax.optimization.nlsq.strategies.executors import (
    ExecutionResult,
    LargeDatasetExecutor,
    OptimizationExecutor,
    StandardExecutor,
    StreamingExecutor,
    get_executor,
)
from xpcsjax.optimization.nlsq.strategies.residual import (
    StratifiedResidualFunction,
    create_stratified_residual_function,
)
from xpcsjax.optimization.nlsq.strategies.residual_jit import (
    StratifiedResidualFunctionJIT,
)
from xpcsjax.optimization.nlsq.strategies.sequential import (
    JAC_SAMPLE_SIZE,
    optimize_per_angle_sequential,
)
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

__all__ = [
    # NLSQ Package Integration
    # Core NLSQ classes
    "CurveFit",
    "curve_fit",
    "NLSQ_CURVEFIT_AVAILABLE",
    # OptimizationGoal (still available in NLSQ)
    "OptimizationGoal",  # FAST, ROBUST, GLOBAL, MEMORY_EFFICIENT, QUALITY
    "NLSQ_GOAL_AVAILABLE",
    # Global optimization (Multi-Start)
    "GlobalOptimizationConfig",
    "MultiStartOrchestrator",
    "NLSQ_GLOBAL_OPT_AVAILABLE",
    # CMA-ES Global Optimization (NLSQ)
    "CMAES_PRESETS",
    "CMAESConfig",
    "CMAESDiagnostics",
    "CMAESOptimizer",
    "MethodSelector",
    "auto_configure_cmaes_memory",
    "compute_default_popsize",
    "estimate_cmaes_memory_gb",
    "is_evosax_available",
    "NLSQ_CMAES_AVAILABLE",
    # Stability and recovery
    "NumericalStabilityGuard",
    "NLSQOptimizationRecovery",
    "NLSQ_STABILITY_AVAILABLE",
    # Caching
    "NLSQMemoryManager",
    "get_memory_manager",
    "NLSQ_CACHING_AVAILABLE",
    # Result types
    "CurveFitResult",
    "NLSQ_RESULT_AVAILABLE",
    # Streaming
    "AdaptiveHybridStreamingOptimizer",
    "HybridStreamingConfig",
    "NLSQ_STREAMING_AVAILABLE",
    # xpcsjax Core
    "fit_nlsq_jax",
    "fit_nlsq_multistart",
    "fit_nlsq_cmaes",
    "fit_with_cmaes",
    "CMAESWrapper",
    "CMAESWrapperConfig",
    "CMAESResult",
    "NLSQResult",
    "JAX_AVAILABLE",
    "NLSQ_AVAILABLE",
    "_get_param_names",
    # Configuration
    "NLSQConfig",
    "HybridRecoveryConfig",
    # Anti-degeneracy defense system
    "AntiDegeneracyConfig",
    "AntiDegeneracyController",
    "ParameterIndexMapper",
    # Multi-start
    # NOTE: No subsampling - numerical precision takes priority
    "MultiStartConfig",
    "MultiStartResult",
    "SingleStartResult",
    "generate_lhs_starts",
    "generate_mixed_starts",
    "generate_random_starts",
    "screen_starts",
    "detect_degeneracy",
    "run_multistart_nlsq",
    "include_custom_starts",
    "check_zero_volume_bounds",
    "validate_n_starts_for_lhs",
    # Wrapper (legacy)
    "NLSQWrapper",
    "OptimizationResult",
    "FunctionEvaluationCounter",
    # Adapter (recommended)
    "NLSQAdapter",
    "AdapterConfig",
    "get_adapter",
    "is_adapter_available",
    # Model caching
    "get_or_create_model",
    "clear_model_cache",
    "get_cache_stats",
    # Chunking
    "StratificationDiagnostics",
    "analyze_angle_distribution",
    "compute_stratification_diagnostics",
    "create_angle_stratified_data",
    "create_angle_stratified_indices",
    "estimate_stratification_memory",
    "format_diagnostics_report",
    "should_use_stratification",
    # Residual
    "StratifiedResidualFunction",
    "StratifiedResidualFunctionJIT",
    "create_stratified_residual_function",
    # Sequential
    "JAC_SAMPLE_SIZE",
    "optimize_per_angle_sequential",
    # Data Preparation (new in Dec 2025)
    "PreparedData",
    "ExpandedParameters",
    "expand_per_angle_parameters",
    "validate_bounds",
    "validate_initial_params",
    "convert_bounds_to_nlsq_format",
    "build_parameter_labels",
    "classify_parameter_status",
    # Result Building (new in Dec 2025)
    "QualityMetrics",
    "ResultBuilder",
    "compute_quality_metrics",
    "compute_uncertainties",
    "normalize_nlsq_result",
    "determine_convergence_status",
    # Fit Computation (new in Dec 2025)
    "compute_theoretical_fits",
    "normalize_analysis_mode",
    "get_physical_param_count",
    "extract_parameters_from_result",
    # Executors (new in Dec 2025)
    "ExecutionResult",
    "OptimizationExecutor",
    "StandardExecutor",
    "LargeDatasetExecutor",
    "StreamingExecutor",
    "get_executor",
    # Memory management and unified strategy selection (Jan 2026)
    "DEFAULT_MEMORY_FRACTION",
    "FALLBACK_THRESHOLD_GB",
    "NLSQStrategy",
    "StrategyDecision",
    "detect_total_system_memory",
    "estimate_peak_memory_gb",
    "get_adaptive_memory_threshold",
    "select_nlsq_strategy",
    # Parameter utilities (extracted Jan 2026)
    "build_parameter_labels_utils",
    "classify_parameter_status_utils",
    "compute_consistent_per_angle_init",
    "compute_jacobian_stats",
    "sample_xdata",
    # Architecture refactoring
    "NLSQAdapterBase",
]


# ============================================================================
# xpcsjax single-entry public wrapper
# ============================================================================
from collections.abc import Callable
from pathlib import Path as _Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from xpcsjax.config import ConfigManager


# Data-dict aliases for the correlation stack, time axes and angles (homodyne
# loader, heterodyne cache and synthetic-test spellings).
_FINITE_REQUIRED_KEYS = (
    "c2_exp",
    "c2",
    "g2",
    "t1",
    "t2",
    "phi_angles_list",
    "phi_angles",
    "phi",
)


def _require_finite_arrays(data: Any) -> None:
    """Raise ``ValueError`` naming the first correlation/time/angle array with NaN/inf.

    Same rule as the loader's ``_validate_loaded_arrays`` (``xpcs_loader.py``): these
    arrays must be finite. ``wavevector_q_list`` is deliberately not checked there
    (NaN is a legitimate masked-pair sentinel). Weights/sigma are not checked: a
    zero weight is a legitimate mask.
    """
    import numpy as _np

    if not hasattr(data, "get"):
        return
    for key in _FINITE_REQUIRED_KEYS:
        value = data.get(key)
        if value is None:
            continue
        try:
            arr = _np.asarray(value, dtype=_np.float64)
        except (TypeError, ValueError):
            continue
        if arr.size and not _np.all(_np.isfinite(arr)):
            raise ValueError(
                f"fit_nlsq: data[{key!r}] contains NaN/inf values; refusing to fit corrupt data."
            )


def fit_nlsq(
    data: dict[str, Any],
    config: "ConfigManager | str | _Path",
    *,
    on_iteration: Callable[[int, float], None] | None = None,
) -> "OptimizationResult":
    """Run the xpcsjax NLSQ fit for either physics model.

    Single public entry point for non-linear least squares curve fitting in
    xpcsjax. It reads ``analysis_mode`` from ``config`` and dispatches:
    ``two_component`` / ``heterodyne`` modes go to the heterodyne orchestration,
    everything else (``laminar_flow``, ``static_anisotropic``,
    ``static_isotropic``) goes to the homodyne path
    (:func:`xpcsjax.optimization.nlsq.core.fit_nlsq_jax`). Within each path,
    memory-aware strategy routing, the anti-degeneracy controller, and any
    configured global escapes (CMA-ES / multistart) are selected automatically
    from the config — there is no second optimizer pathway and no Bayesian /
    MCMC route (out of scope for xpcsjax by design).

    Parameters
    ----------
    data : dict
        XPCS data dict. For the homodyne path, the dict returned by
        :func:`xpcsjax.data.load_xpcs_data`. For custom static or laminar_flow
        data, supply ``c2_exp`` as an ``(n_phi, N, N)`` stack on a shared time
        axis. The unstratified in-memory wrapper interpolates the diagonal
        from adjacent off-diagonals to match the model. Set
        ``_diagonal_corrected=True`` to preserve custom preprocessing.
        Supplied ``sigma`` weights still apply to the corrected observations.

        For the heterodyne path, a dict
        carrying the correlation stack under ``c2_exp`` or ``c2`` (a
        ``(n_phi, N, N)`` stack or a single-angle ``(N, N)`` matrix) and the
        detector angles under ``phi_angles_list``, ``phi_angles``, or ``phi``
        (degrees). An optional ``weights`` array enables weighted least squares.
    config : ConfigManager or str or pathlib.Path
        A pre-built :class:`xpcsjax.config.ConfigManager`, or a path to a YAML
        config file (coerced to a ``ConfigManager``).

    Returns
    -------
    OptimizationResult
        The completed fit. Both paths return the same
        :class:`~xpcsjax.optimization.nlsq.results.OptimizationResult` type.

        The heterodyne path returns one for every per-angle scaling mode —
        ``"constant"``, ``"individual"``, and ``"auto"`` (which resolves
        internally to ``"averaged"`` for ``n_phi >= 3`` or ``"individual"``
        otherwise). Mode-specific per-angle data
        (``chi2_per_angle``, ``parameter_names``,
        ``contrast_per_angle`` / ``offset_per_angle``, etc.) lives under
        :attr:`result.nlsq_diagnostics <OptimizationResult.nlsq_diagnostics>`.

    Raises
    ------
    ValueError
        If ``c2_exp`` / ``c2`` / ``g2``, a time axis or an angle array contains NaN/inf.
    KeyError
        If the heterodyne path is selected but the ``data`` dict lacks a
        correlation stack (``c2_exp`` / ``c2``) or an angle array
        (``phi_angles_list`` / ``phi_angles`` / ``phi``).

    See Also
    --------
    OptimizationResult : The result type returned by this function.
    xpcsjax.optimization.nlsq.core.fit_nlsq_jax : Homodyne fit entry point.
    xpcsjax.optimization.nlsq.heterodyne_views : Post-hoc per-angle
        reconstruction helpers (``reconstruct_per_angle_scaling``,
        ``per_angle_chi2``).

    Notes
    -----
    ``on_iteration`` is honored on the homodyne/laminar standard in-memory path
    only; on ``two_component`` it is accepted and ignored.

    Mode dispatch is case- and separator-insensitive: ``"two-component"`` is
    normalized to ``"two_component"`` before routing.

    Examples
    --------
    >>> from xpcsjax import fit_nlsq, load_xpcs_data
    >>> data = load_xpcs_data("config_laminar.yaml")  # doctest: +SKIP
    >>> result = fit_nlsq(data, "config_laminar.yaml")  # doctest: +SKIP
    >>> result.success  # doctest: +SKIP
    True
    >>> result.reduced_chi_squared  # doctest: +SKIP
    1.07
    """
    _require_finite_arrays(data)

    if isinstance(config, (str, _Path)):
        from xpcsjax.config import ConfigManager

        config = ConfigManager(str(config))

    # Before dispatch and outside every solver-fallback handler.
    check_loss_name(config)

    mode = ""
    if hasattr(config, "config") and config.config:
        mode = config.config.get("analysis_mode", "")
        if not mode:
            opt = config.config.get("optimization", {})
            if isinstance(opt, dict):
                nlsq_sect = opt.get("nlsq", {})
                if isinstance(nlsq_sect, dict):
                    mode = nlsq_sect.get("analysis_mode", "")
    mode = str(mode).lower().replace("-", "_")
    if mode in ("two_component", "heterodyne"):
        from xpcsjax.optimization.nlsq.heterodyne_result_builder import (
            label_unidentified_fraction_parameters,
        )

        result = label_unidentified_fraction_parameters(_fit_nlsq_heterodyne(data, config))
        if isinstance(result, OptimizationResult):
            # The homodyne routes' rule, plus ``weights``: the uncertainty this mode reads.
            result.sigma_is_default = "sigma" not in data and data.get("weights") is None
        return result

    # Homodyne path — passes on_iteration to the core engine.
    return fit_nlsq_jax(data, config, on_iteration=on_iteration)


def _estimate_heterodyne_points(c2: "Any", phi: "Any") -> int:
    """Total scalar count of a heterodyne ``c2`` stack.

    Accepts the in-memory layouts produced by the heterodyne loader: a 2-D
    single-angle ``(N, N)`` correlation matrix or a 3-D ``(n_phi, N, N)`` stack.
    ``phi`` is accepted for signature symmetry with the stratification gate but
    is not needed for the count (the angle axis is already the leading dim).
    """
    import numpy as _np

    arr = _np.asarray(c2)
    if arr.ndim == 2:
        return int(arr.shape[0] * arr.shape[1])
    return int(arr.shape[0] * arr.shape[1] * arr.shape[2])


def _safe_log_heterodyne_start(nlsq_cfg: Any, analysis_mode: str, n_phi: int) -> None:
    """Best-effort opening ``NLSQ OPTIMIZATION`` banner for the heterodyne path.

    Logging must never break a fit: guarded so stubbed dispatch unit tests
    (which may replace ``heterodyne_core`` or pass a sentinel config) skip the
    banner instead of raising.
    """
    try:
        from xpcsjax.optimization.nlsq.heterodyne_core import log_heterodyne_start

        per_angle_mode = str(getattr(nlsq_cfg, "per_angle_mode", "auto"))
        log_heterodyne_start(analysis_mode, per_angle_mode, n_phi)
    except Exception:  # nosec B110 # pragma: no cover - logging is non-critical, never fatal
        pass


def _safe_configure_cpu_threading() -> None:
    """Best-effort CPU/HPC threading configuration for the heterodyne path.

    Mirrors the homodyne ``fit_nlsq_jax`` call (``core.py``) so ``two_component``
    fits emit the same ``xpcsjax.device.cpu`` configuration banner as
    ``laminar_flow``. The call is numerically inert — it only configures thread
    counts and logs — and is guarded so a missing optional dependency or an
    already-initialised JAX backend never breaks a fit.
    """
    try:
        from xpcsjax.device.cpu import configure_cpu_threading

        configure_cpu_threading()
    except Exception:  # nosec B110 # pragma: no cover - setup/logging is non-critical
        pass


def _safe_log_memory_strategy() -> None:
    """Best-effort ``memory_strategy_selection`` phase + adaptive-threshold log.

    Emits the same ``xpcsjax.optimization.nlsq.memory`` block the homodyne path
    logs (the ``Phase 'memory_strategy_selection'`` banner plus the
    ``Adaptive memory threshold`` line) so ``two_component`` matches
    ``laminar_flow``. Only the *threshold* is computed and logged — no strategy
    decision is taken here (heterodyne routing uses its own ``heterodyne_memory``
    module), which deliberately avoids emitting a misleading ``Auto-switching``
    line. Guarded so it never breaks a fit.
    """
    try:
        from xpcsjax.optimization.nlsq import memory as _memory
        from xpcsjax.utils.logging import log_phase

        with log_phase("memory_strategy_selection", logger=_memory.logger):
            _memory.get_adaptive_memory_threshold(_memory.DEFAULT_MEMORY_FRACTION)
    except Exception:  # nosec B110 # pragma: no cover - logging is non-critical
        pass


def _safe_log_heterodyne_initial_params(yaml_dict: Any) -> None:
    """Log the homodyne-parity ``Using initial parameters from configuration`` line.

    Only emitted when the merged config actually carries a non-empty
    ``initial_parameters`` block (which the heterodyne flat-format override path
    consumes), so the line is never logged untruthfully. Logged under the
    ``heterodyne_core`` namespace — the heterodyne analogue of homodyne's
    ``nlsq.core`` preamble. Guarded so it never breaks a fit.
    """
    try:
        if not (isinstance(yaml_dict, dict) and yaml_dict.get("initial_parameters")):
            return
        from xpcsjax.utils.logging import get_logger

        get_logger("xpcsjax.optimization.nlsq.heterodyne_core").info(
            "Using initial parameters from configuration"
        )
    except Exception:  # nosec B110 # pragma: no cover - logging is non-critical
        pass


def _safe_log_heterodyne_completion(result: Any, model: Any, n_phi: int) -> None:
    """Best-effort homodyne-parity completion logging for the heterodyne path.

    Labels unidentifiable uncertainties on ``result`` first, so the block can mark
    them; ``fit_nlsq`` applies the same label again in case this step fails.

    Logging must never break a fit: the call is guarded so that dispatch unit
    tests using lightweight stubs (a fake model without ``param_manager``, a
    sentinel result, or a replaced ``heterodyne_core`` module) skip the block
    instead of raising. Real runs always carry a model + ``OptimizationResult``
    with the required attributes and log the full block.
    """
    try:
        from xpcsjax.optimization.nlsq.heterodyne_core import log_heterodyne_completion
        from xpcsjax.optimization.nlsq.heterodyne_result_builder import (
            label_unidentified_fraction_parameters,
        )

        # Label first, so the block below can mark the uncertainties it prints.
        label_unidentified_fraction_parameters(result)

        param_manager = getattr(model, "param_manager", None)
        if param_manager is None:
            return

        # Read the parameter-name/physics-count contract from the RESULT ITSELF
        # instead of hardcoding ALL_PARAM_NAMES/14. This function is the shared
        # chokepoint for every heterodyne dispatch site -- including producers
        # (e.g. the engine route, the sequential per-angle aggregate) that are
        # not guaranteed to always emit the full-14-physics expanded layout.
        # `diagnostics["parameter_names"]` (when present) is already sized and
        # ordered to match `result.parameters` exactly -- physics + scaling, in
        # whatever layout that producer used -- so this self-adapts instead of
        # silently misattributing names against a future non-expanded producer
        # (bugfix: codex/agy audit finding #3, 2026-07-29, generalized).
        diag = result.nlsq_diagnostics or {}
        param_names = diag.get("parameter_names") or list(param_manager.varying_names)
        n_physics = result.n_physics if result.n_physics is not None else len(param_names)

        log_heterodyne_completion(
            result,
            param_names,
            n_physics,
            n_phi,
        )
    except Exception:  # nosec B110 # pragma: no cover - logging is non-critical, never fatal
        pass


def _single_angle_costs(n_phi: int) -> Any:
    """Return the context under which fits attach their data-only cost (single angle only)."""
    from contextlib import nullcontext

    from xpcsjax.optimization.nlsq.robust_loss import ranking_costs

    return ranking_costs() if n_phi == 1 else nullcontext()


def _fit_nlsq_heterodyne(
    data: dict[str, Any],
    config: "ConfigManager",
) -> "OptimizationResult":
    """Dispatch the heterodyne multi-phi fit through the ported orchestration.

    The xpcsjax homodyne loader does not produce a heterodyne-style data dict
    (the source heterodyne cache uses ``c2`` / ``phi`` keys), so this helper
    accepts both layouts:

    - ``c2_exp`` / ``c2``: experimental 3-D stack ``(n_phi, N, N)`` or
      single-angle ``(N, N)``.
    - ``phi_angles_list`` / ``phi_angles`` / ``phi``: 1-D array of detector
      angles (degrees).

    All other physics inputs (``t, q, dt``) are sourced from the
    :class:`HeterodyneModel` constructed from the YAML config.
    """
    import numpy as _np

    from xpcsjax.core.heterodyne_model_stateful import HeterodyneModel
    from xpcsjax.optimization.nlsq.heterodyne_config import (
        NLSQConfig as _HeterodyneNLSQConfig,
    )
    from xpcsjax.optimization.nlsq.heterodyne_core import (
        fit_nlsq_multi_phi,
        log_enable_escape_hint,
    )

    # Raw YAML dict for HeterodyneModel.from_config and NLSQConfig.from_dict.
    # fit_nlsq has already coerced str/Path → ConfigManager, so config.config
    # is always present here.
    yaml_dict = config.config

    model = HeterodyneModel.from_config(yaml_dict)

    # NLSQConfig.from_dict expects a flat NLSQ section (max_iterations,
    # enable_cmaes, recovery, …). Production YAMLs nest it under
    # ``optimization.nlsq``; without unwrapping, every nested setting is
    # silently dropped and the solver runs with defaults.
    opt_block = yaml_dict.get("optimization", {}) if isinstance(yaml_dict, dict) else {}
    nested_nlsq = opt_block.get("nlsq") if isinstance(opt_block, dict) else None
    if isinstance(nested_nlsq, dict) and nested_nlsq:
        nlsq_dict = dict(nested_nlsq)
        top_mode = yaml_dict.get("analysis_mode") if isinstance(yaml_dict, dict) else None
        if top_mode is not None and "analysis_mode" not in nlsq_dict:
            nlsq_dict["analysis_mode"] = top_mode
    else:
        nlsq_dict = yaml_dict

    nlsq_cfg = _HeterodyneNLSQConfig.from_dict(nlsq_dict)
    if nlsq_cfg.x_scale_map:
        # Warned here, before route selection: no heterodyne solver reads the map.
        from xpcsjax.utils.logging import get_logger

        get_logger(__name__).warning(
            "x_scale_map is not read by two_component fits and is ignored (%d entries); "
            'use x_scale ("jac" or a list) instead',
            len(nlsq_cfg.x_scale_map),
        )

    # The streaming route and the setup banners read the raw block, so the master switch
    # (either spelling) is resolved into it here; the solvers read ``nlsq_cfg``.
    ad_dict = nlsq_dict.get("anti_degeneracy") if isinstance(nlsq_dict, dict) else None
    if not nlsq_cfg.enable_anti_degeneracy:
        from xpcsjax.optimization.nlsq.strategies.hybrid_streaming_layers import (
            apply_master_switch,
        )
        from xpcsjax.utils.logging import get_logger

        ad_dict = apply_master_switch(
            {**(ad_dict if isinstance(ad_dict, dict) else {}), "enable": False},
            get_logger(__name__),
        )

    # Extract c2 + phi from data dict, accepting either heterodyne or
    # xpcsjax-loader key names.
    if "c2_exp" in data:
        c2 = _np.asarray(data["c2_exp"])
    elif "c2" in data:
        c2 = _np.asarray(data["c2"])
    else:
        raise KeyError(
            f"heterodyne dispatch requires 'c2_exp' or 'c2' in the data dict; got keys {list(data)}"
        )

    if "phi_angles_list" in data:
        phi = _np.asarray(data["phi_angles_list"], dtype=_np.float64)
    elif "phi_angles" in data:
        phi = _np.asarray(data["phi_angles"], dtype=_np.float64)
    elif "phi" in data:
        phi = _np.asarray(data["phi"], dtype=_np.float64)
    else:
        raise KeyError(
            "heterodyne dispatch requires 'phi_angles_list', 'phi_angles', "
            f"or 'phi' in the data dict; got keys {list(data)}"
        )

    # Optional weights for weighted least squares.
    weights = data.get("weights")
    if weights is not None:
        weights = _np.asarray(weights)

    if getattr(getattr(model, "param_manager", None), "n_varying", None) == 0:
        from xpcsjax.optimization.nlsq.heterodyne_core import _resolve_effective_mode

        if _resolve_effective_mode(nlsq_cfg, len(phi)) == "constant":
            raise ValueError(
                "fixed_parameters/active_parameters/equal min and max bounds leave nothing "
                "left to optimize: every physics parameter is fixed or excluded, and "
                "per_angle_mode 'constant' also holds contrast and offset. Free at least "
                "one physics parameter, or choose another per_angle_mode."
            )

    _safe_log_heterodyne_start(
        nlsq_cfg,
        str(getattr(nlsq_cfg, "analysis_mode", "two_component") or "two_component"),
        len(phi),
    )

    # Setup-log parity with the homodyne/laminar path (``core.fit_nlsq_jax``):
    # configure CPU/HPC threading, note config-sourced initial parameters, and
    # emit the adaptive memory-threshold + ``memory_strategy_selection`` phase.
    # All three are best-effort and numerically inert — heterodyne routing is
    # unchanged; this only restores the matching log narrative.
    _safe_configure_cpu_threading()
    _safe_log_heterodyne_initial_params(yaml_dict)
    _safe_log_memory_strategy()

    # Sync the model's internal time axis with the data shape (the source
    # heterodyne pipeline drops the leading time point, shrinking N by 1).
    n_data = c2.shape[-1]
    n_model = int(model.t.shape[0])
    if n_data != n_model:
        # Build a numpy view of the trimmed time axis and re-attach.
        # ``frames_clamped_at_end``: the loader clamped end_frame to the file's
        # extent, so the shortfall is at the TAIL, not leading-frame exclusion.
        model.sync_time_axis(
            _np.arange(n_data, dtype=_np.float64),
            n_tail_clamped=int(data.get("frames_clamped_at_end", 0) or 0),
        )

    # Multi-start dispatch (mirrors homodyne core.py:374-392). Reads the nested
    # multi_start section; CMA-ES keeps precedence (it owns the enable_cmaes
    # branch inside fit_nlsq_multi_phi).
    ms_dict = nlsq_dict.get("multi_start", {}) if isinstance(nlsq_dict, dict) else {}
    # Read CMA-ES enablement from the PARSED config so BOTH the nested
    # (``cmaes.enable``) and FLAT (``enable_cmaes``) YAML forms are honored —
    # NLSQConfig.from_dict folds the nested block into the flat ``enable_cmaes``
    # field. Reading the raw nested dict alone would miss a flat
    # ``optimization.nlsq.enable_cmaes: true`` and let multistart/hybrid/
    # stratified-LS intercept before CMA-ES. This single change fixes the
    # multistart, hybrid, AND stratified-LS precedence gates.
    cmaes_on = bool(getattr(nlsq_cfg, "enable_cmaes", False))
    # The FLAT ``multistart`` field is a SEPARATE global escape from the nested
    # ``multi_start.enable`` dict above: it is consumed inside fit_nlsq_multi_phi
    # (heterodyne_core.py — ``escape_kind = "multistart"``), not by this
    # dispatcher. Like ``cmaes_on`` it must gate the engine route OFF (the engine
    # route runs no global escape), else a flat-``multistart`` fit with the
    # default auto budget would silently return the plain engine solve and drop
    # the escape. See the engine-route gate below.
    multistart_on = bool(getattr(nlsq_cfg, "multistart", False))
    # ``not multistart_on`` mirrors the hybrid_streaming/stratified-LS/engine-route
    # gates below: without it, a config that sets BOTH the nested
    # ``multi_start.enable`` and the flat ``multistart`` scalar would run the
    # outer (n_starts+1)-candidate driver with EACH candidate re-running its own
    # flat-multistart escape inside fit_nlsq_multi_phi — an ~N*M blowup instead
    # of the intended single escape.
    if (
        isinstance(ms_dict, dict)
        and ms_dict.get("enable", False)
        and not cmaes_on
        and not multistart_on
    ):
        from xpcsjax.optimization.nlsq.heterodyne_logging import (
            log_strategy_selection as _log_strategy,
        )
        from xpcsjax.optimization.nlsq.heterodyne_multistart import (
            build_multistart_config,
            fit_nlsq_multistart_heterodyne,
        )

        _log_strategy("multi_start", "multi_start.enable=True")
        ms_cfg = build_multistart_config(ms_dict)
        result = fit_nlsq_multistart_heterodyne(model, c2, phi, nlsq_cfg, weights, ms_cfg)
        _safe_log_heterodyne_completion(result, model, len(phi))
        return result

    # Hybrid-streaming dispatch (Phase 2). Mirrors homodyne wrapper.py:1119-1165:
    # fire only when the memory tier requires streaming (LARGE/STREAMING) so the
    # template's default hybrid_streaming.enable: true does not stream small data.
    # Precedence: cmaes > multi_start > hybrid_streaming > local.
    # `enable` defaults to False (homodyne parity, wrapper.py:1109): a config that
    # omits the hybrid_streaming section opts out, so the gate never touches
    # select_nlsq_strategy / model.param_manager for non-hybrid fits. The shipped
    # template sets enable: true explicitly, so template users still get it.
    # ``multistart_on`` gates this OFF for the same reason as ``cmaes_on``: the flat
    # ``multistart`` escape is owned by fit_nlsq_multi_phi (the hybrid path runs no
    # global escape), so letting hybrid intercept a flat-multistart fit at a
    # LARGE/STREAMING tier would silently ship a different optimizer than
    # configured. Pinned by ``test_flat_multistart_precedence_over_hybrid``.
    hybrid_dict = nlsq_dict.get("hybrid_streaming", {}) if isinstance(nlsq_dict, dict) else {}
    if (
        not cmaes_on
        and not multistart_on
        and isinstance(hybrid_dict, dict)
        and hybrid_dict.get("enable", False)
    ):
        from xpcsjax.optimization.nlsq.heterodyne_memory import (
            NLSQStrategy,
            select_nlsq_strategy,
        )
        from xpcsjax.utils.logging import get_logger as _get_logger

        _logger = _get_logger(__name__)
        decision = select_nlsq_strategy(
            int(_np.asarray(c2).size), int(model.param_manager.n_varying)
        )
        if decision.strategy in (NLSQStrategy.LARGE, NLSQStrategy.STREAMING):
            from xpcsjax.optimization.nlsq.heterodyne_logging import (
                log_strategy_selection as _log_strategy,
            )
            from xpcsjax.optimization.nlsq.heterodyne_result_builder import (
                build_hybrid_streaming_result,
                restore_input_angle_order,
                sorted_angle_inputs,
            )
            from xpcsjax.optimization.nlsq.heterodyne_stratified_data import (
                build_heterodyne_stratified_data,
            )
            from xpcsjax.optimization.nlsq.strategies.heterodyne_hybrid_streaming import (
                fit_with_stratified_hybrid_streaming_heterodyne,
            )

            _log_strategy("hybrid_streaming", f"memory tier {decision.strategy.name}")
            # The solve keeps per-angle scaling in SORTED-phi slots. Present sorted
            # data (distinct, non-ascending phi only), then map the result back to
            # the caller's row order below.
            _sorted_in = sorted_angle_inputs(c2, phi, weights)
            _order = None
            if _sorted_in is not None:
                _order, _c2_h, _phi_h, _w_h = _sorted_in
            else:
                _c2_h, _phi_h, _w_h = c2, phi, weights
            strat = build_heterodyne_stratified_data(model, _c2_h, _phi_h, _w_h)
            lower, upper = model.param_manager.get_bounds()
            popt, pcov, info = fit_with_stratified_hybrid_streaming_heterodyne(
                stratified_data=strat,
                model=model,
                physical_param_names=list(model.param_manager.varying_names),
                initial_params=_np.asarray(
                    model.param_manager.get_initial_values(), dtype=_np.float64
                ),
                bounds=(_np.asarray(lower), _np.asarray(upper)),
                hybrid_config=hybrid_dict,
                anti_degeneracy_config=ad_dict,
                loss=nlsq_cfg.loss,
            )
            _ad = info.get("anti_degeneracy") or {}
            _hs_mode = _ad.get("per_angle_mode")
            if _order is not None and _hs_mode != "individual":
                # constant: frozen scaling slots are sorted-phi; averaged has none.
                _inv = _np.argsort(_order)
                for _k in ("contrast_per_angle_fixed", "offset_per_angle_fixed"):
                    if _k in _ad:
                        _ad[_k] = _np.asarray(_ad[_k])[_inv]
            result = build_hybrid_streaming_result(
                model=model,
                popt=popt,
                pcov=pcov,
                info=info,
                phi_angles=_phi_h if _hs_mode == "individual" else phi,
            )
            if _order is not None and _hs_mode == "individual":
                result = restore_input_angle_order(result, _order)
            _safe_log_heterodyne_completion(result, model, len(phi))
            return result
        _logger.debug(
            "hybrid_streaming enabled but memory tier is %s (< LARGE); using standard joint fit",
            decision.strategy,
        )

    # Standard tier: homodyne-mirrored stratification gate.
    # Mirror homodyne: stratify when per-angle + >100k points + balanced angles;
    # engage the stratified-LS solver only at >=1M (homodyne's stratified-LS gate).
    from xpcsjax.optimization.nlsq.heterodyne_config import (
        StratificationConfig as _StratificationConfig,
    )
    from xpcsjax.optimization.nlsq.strategies.chunking import (
        analyze_angle_distribution,
        should_use_stratification,
    )

    # Stratification lives at ``optimization.stratification`` -- a SIBLING of
    # ``optimization.nlsq`` (homodyne wrapper.py:_apply_stratification_if_needed),
    # so it must be read from ``opt_block``, NOT from the unwrapped ``nlsq_dict``.
    strat_cfg = _StratificationConfig.from_optimization_block(opt_block)

    n_points = _estimate_heterodyne_points(c2, phi)
    # ``imbalance`` here is computed from the per-angle ``phi`` list (each unique
    # angle counted once), mirroring upstream homodyne's gate
    # (wrapper.py:_apply_stratification_if_needed → ``analyze_angle_distribution(phi)``)
    # 1:1 — homodyne feeds the same per-angle array, not a per-point distribution.
    # It DOES drive a real routing decision below (the configured
    # ``max_imbalance_ratio`` gate), but the TRUE per-point angle imbalance is
    # applied inside the stratified path itself: ``reorder_for_stratification`` →
    # ``create_angle_stratified_indices`` runs ``analyze_angle_distribution`` over
    # the filtered per-point ``phi_idx_filtered`` support. Switching this gate to a
    # per-point distribution would diverge from homodyne (and would require
    # materializing the flat support before the routing decision), so it is left as
    # the homodyne-parity per-angle imbalance.
    imbalance = float(analyze_angle_distribution(_np.asarray(phi)).imbalance_ratio)
    # Pass ``imbalance_ratio=0.0`` so ``should_use_stratification``'s hard-coded
    # 5.0 cutoff never fires here; we apply the CONFIGURED threshold ourselves
    # below. This lets ``max_imbalance_ratio`` move the cutoff in BOTH directions
    # (tighten below 5.0 OR loosen above it), not merely tighten it. The
    # point-count (>100k) and single-angle checks inside should_use_stratification
    # still apply.
    use_strat, _reason = should_use_stratification(
        n_points=n_points,
        n_angles=len(phi),
        per_angle_scaling=True,
        imbalance_ratio=0.0,
    )
    # ``enabled: false`` disables; ``enabled: true`` and ``"auto"`` are equivalent
    # for heterodyne -- there is no separate force-on path because the ``>=1M``
    # stratified-LS solver gate below is the real control (stratification only
    # changes the solver, which engages at >=1M regardless of this flag).
    if strat_cfg.is_disabled():
        use_strat = False
    # Apply the CONFIGURED imbalance threshold (this is now the SOLE imbalance
    # gate, honoring ``optimization.stratification.max_imbalance_ratio`` exactly).
    if use_strat and imbalance > strat_cfg.max_imbalance_ratio:
        from xpcsjax.utils.logging import get_logger as _get_logger

        _get_logger(__name__).debug(
            "angle imbalance %.2f > configured max_imbalance_ratio %.2f; stratified-LS skipped",
            imbalance,
            strat_cfg.max_imbalance_ratio,
        )
        use_strat = False

    # Only resolve the effective per-angle mode when the stratified-LS gate could
    # actually fire (CMA-ES off, stratification chosen, and >= 1M points). This
    # keeps the heterodyne_core import lazy so dispatch unit tests that stub
    # heterodyne_core (and never reach the 1M gate) are unaffected.
    # ``multistart_on`` gates this OFF alongside ``cmaes_on``: the flat
    # ``multistart`` escape is owned by fit_nlsq_multi_phi and the stratified-LS
    # path runs no global escape, so a flat-multistart fit at >=1M must fall
    # through to fit_nlsq_multi_phi rather than be silently intercepted here.
    # Pinned by ``test_flat_multistart_skips_stratified_ls``.
    if not cmaes_on and not multistart_on and use_strat and n_points >= 1_000_000:
        # ``constant``, ``averaged``, and ``individual`` all route to stratified-LS
        # after Phase 3. ``averaged`` / ``individual`` use the JOINT stratified-LS
        # objective, consistent with the in-memory ``_fit_joint_multi_phi`` path
        # (``individual`` is a JOINT fit; ``_aggregate_individual_results``
        # is only the config-is-None fallback and never resolves
        # here — so there is NO objective discontinuity at the 1M boundary for
        # individual). ``constant`` freezes scaling from quantiles and solves
        # physics-only on the stratified-LS path.
        from xpcsjax.optimization.nlsq.heterodyne_core import _resolve_effective_mode

        effective_mode = _resolve_effective_mode(nlsq_cfg, len(phi))
    else:
        effective_mode = None

    _stratified_ls_fallback = False
    if effective_mode in ("constant", "averaged", "individual"):
        try:
            from xpcsjax.optimization.nlsq import heterodyne_stratified_ls as _hsl
            from xpcsjax.optimization.nlsq.heterodyne_logging import (
                log_strategy_selection as _log_strategy,
            )

            _log_strategy(
                "stratified_least_squares",
                f"{int(n_points):,} points >= 1M, per_angle_mode={effective_mode}",
            )
            result = _hsl.fit_heterodyne_stratified_least_squares(
                model=model,
                c2=c2,
                phi=phi,
                config=nlsq_cfg,
                weights=weights,
                target_chunk_size=strat_cfg.target_chunk_size,
                shuffle=True,
                use_index_based=strat_cfg.use_index_based,
                check_memory_safety=strat_cfg.check_memory_safety,
                anti_degeneracy_dict=ad_dict,
            )
            _safe_log_heterodyne_completion(result, model, len(phi))
            return result
        # Phase-2: intentionally left — implements the keep-better/fallback contract; conversion would risk parity.
        except Exception as exc:  # best-effort: never let stratification break a fit
            from xpcsjax.utils.logging import get_logger as _get_logger

            _get_logger(__name__).warning(
                "Heterodyne stratified-LS failed (%s); falling back to in-memory joint fit.",
                exc,
            )
            # Surface the fallback so the caller can distinguish "stratified
            # succeeded" from "stratified failed → OOM-prone in-memory path".
            _stratified_ls_fallback = True
    elif effective_mode is not None:
        # All in-scope resolved modes (constant / averaged / individual) route to
        # stratified-LS above after Phase 3. This branch is now defensive only:
        # it fires only if a future unresolved token slips through. Surface it at
        # WARNING at >=1M so a large fit silently taking the higher-memory in-memory
        # path is VISIBLE. Below 1M stratification would not have engaged anyway, so
        # keep it at debug there.
        from xpcsjax.utils.logging import get_logger as _get_logger

        if n_points >= 1_000_000:
            _get_logger(__name__).warning(
                "per_angle_mode=%s at %d points (>=1M): no stratified expander "
                "wired; using the higher-memory in-memory joint fit (OOM risk).",
                effective_mode,
                int(n_points),
            )
        else:
            _get_logger(__name__).debug(
                "per_angle_mode=%s uses in-memory path; stratified-LS skipped",
                effective_mode,
            )

    from xpcsjax.optimization.nlsq.heterodyne_logging import (
        log_strategy_selection as _log_strategy,
    )

    _log_strategy("standard", f"{int(n_points):,} points (in-memory joint fit)")

    # Laminar-parity anti-degeneracy banners for the IN-MEMORY path.
    # The >=1M stratified-LS path already emits the shared controller's
    # "Auto-selected mode" + "Layer 2/3/4" setup banners and the "Effective
    # per-angle mode" banner (heterodyne_stratified_ls._emit_anti_degeneracy_parity_banners
    # + heterodyne_logging.log_effective_mode). The in-memory joint-fit path (this
    # branch — reached by the engine route AND every fit_nlsq_multi_phi sub-path:
    # plain / cmaes / multistart escape / expansion fallback) historically skipped
    # them, so its log read terser than laminar_flow's. Emit the SAME pair here so
    # two_component in-memory logs match laminar. Banner-only: the numeric solve is
    # untouched and the honest [AS EXECUTED] summary at fit end
    # (log_anti_degeneracy_defense) still reports what actually RAN. Best-effort —
    # a banner failure must never break a fit. Skipped on the stratified-LS failure
    # fallback (``_stratified_ls_fallback``), where the stratified path already
    # emitted these banners before failing (avoids a double emission).
    if not _stratified_ls_fallback:
        try:
            from xpcsjax.optimization.nlsq import heterodyne_logging as _hlog
            from xpcsjax.optimization.nlsq.heterodyne_core import (
                _resolve_effective_mode,
            )
            from xpcsjax.optimization.nlsq.heterodyne_stratified_ls import (
                _emit_anti_degeneracy_parity_banners,
            )

            _n_phi = len(phi)
            # constant/averaged/individual; raises ValueError for out-of-scope
            # tokens (e.g. "unsupported"), which the outer except turns into a no-op.
            _eff_mode = _resolve_effective_mode(nlsq_cfg, _n_phi)
            _n_physics = int(model.param_manager.n_varying)
            _n_scaling = {"constant": 0, "averaged": 2}.get(_eff_mode, 2 * _n_phi)
            # Controller construction banners ("Auto-selected mode" + Layer 2/3/4).
            # No-ops when no nested anti_degeneracy block is configured (flat
            # upstream YAMLs), exactly as on the stratified-LS path.
            _emit_anti_degeneracy_parity_banners(
                anti_degeneracy_dict=ad_dict,
                phi_deg=phi,
                n_physical=_n_physics,
            )
            # "Effective per-angle mode" banner (controller-parity, 60 wide).
            _hlog.log_effective_mode(
                _eff_mode,
                n_phi=_n_phi,
                n_physics=_n_physics,
                n_scaling=_n_scaling,
                threshold=int(getattr(nlsq_cfg, "constant_scaling_threshold", 3)),
            )
        except Exception as _banner_exc:
            from xpcsjax.utils.logging import get_logger as _get_logger

            _get_logger(__name__).debug(
                "In-memory anti-degeneracy parity banners skipped (%s)", _banner_exc
            )

    # In-memory joint fit (<1M, non-escape). The three in-scope per-angle scaling
    # modes (constant / individual / averaged — production constant / individual /
    # auto-at-n_phi>=3) route through the SHARED stratification engine via
    # fit_two_component_via_engine (Task #16b). The engine route does its own
    # frame-0 exclusion + stratification. Best-effort: any routing failure falls
    # back to fit_nlsq_multi_phi so a fit never breaks. A single-angle fit runs
    # BOTH solvers (see below).
    #
    # NOTE: this CHANGES two_component in-memory in-scope-mode results by ~1e-3
    # vs the old direct fit_nlsq_multi_phi path — the accepted no-worse contract
    # (engine SSR <= production SSR), NOT bit-identical. See CLAUDE.md.
    # Best-effort: the whole mode-resolution + engine attempt is guarded so any
    # failure (including the heterodyne_core import being stubbed out by a
    # dispatch unit test that never reaches a real fit) falls back to
    # fit_nlsq_multi_phi. The import stays inside the try so it does NOT eagerly
    # touch heterodyne_core for stubbed callers.
    #
    # The engine route is the NON-ESCAPE in-memory path: it runs a plain joint
    # NLSQ solve with no global-escape logic. The CMA-ES *and* (flat) multistart
    # joint escapes live INSIDE fit_nlsq_multi_phi (heterodyne_core.py —
    # ``escape_kind`` is "cmaes"/"multistart"), and a fit requesting either
    # reaches this branch because neither has a separate dispatcher gate above
    # (the early branch handles only the NESTED ``multi_start.enable``). So when
    # ``cmaes_on`` OR ``multistart_on`` we must NOT route through the engine route
    # (it would silently drop the escape) — leave ``result=None`` so the fit falls
    # through to fit_nlsq_multi_phi, which owns both escape branches. Pinned by
    # ``test_cmaes_precedence_over_hybrid`` and
    # ``test_flat_multistart_skips_engine_route_on_auto_budget``.
    from xpcsjax.optimization.exceptions import EngineRouteDeclined

    het_result: OptimizationResult | None = None
    try:
        if not cmaes_on and not multistart_on:
            from xpcsjax.optimization.nlsq.heterodyne_engine_route import (
                fit_two_component_via_engine,
            )

            # A single-angle fit is compared with ``fit_nlsq_multi_phi`` below by the
            # configured-loss cost, which each fit then carries privately.
            with _single_angle_costs(len(phi)):
                het_result = fit_two_component_via_engine(model, c2, phi, nlsq_cfg, weights)
    except EngineRouteDeclined as _engine_skip:
        # By-design bail: the engine route raises EngineRouteDeclined for the
        # cases it intentionally does not handle (masking or non-unit weights,
        # duplicate phi, an out-of-scope ``per_angle_mode``, fixed or tied
        # physics). Any OTHER
        # NotImplementedError comes from inside the solve and takes the
        # warning branch below. The "auto"/None max_nfev budget is
        # now handled in-route (passed through so nlsq auto-resolves
        # 100*n_params), so it no longer bails here. This is the
        # documented best-effort fallback, NOT an error — log it at INFO so it
        # does not read as a failure in production logs.
        from xpcsjax.utils.logging import get_logger as _get_logger

        _get_logger(__name__).info(
            "Engine route not applicable for this two_component fit (%s); "
            "using fit_nlsq_multi_phi as designed (not an error).",
            _engine_skip,
        )
        het_result = None
    except Exception as _engine_exc:
        from xpcsjax.utils.logging import get_logger as _get_logger

        _get_logger(__name__).warning(
            "Engine-route two_component fit failed unexpectedly (%s: %s); "
            "falling back to fit_nlsq_multi_phi.",
            type(_engine_exc).__name__,
            _engine_exc,
        )
        het_result = None

    if het_result is None:
        het_result = fit_nlsq_multi_phi(model, c2, phi, nlsq_cfg, weights)
    elif len(phi) == 1:
        # With one angle either solver can stop in a worse minimum than the other,
        # and which one does depends on the CPU: run both, keep the lower chi^2.
        # The engine route only reads ``model``, so both start from the same values.
        from xpcsjax.utils.logging import get_logger as _get_logger

        try:
            from xpcsjax.optimization.nlsq.heterodyne_core import _escape_keeps_candidate

            with _single_angle_costs(1):
                other = fit_nlsq_multi_phi(model, c2, phi, nlsq_cfg, weights)
            from xpcsjax.optimization.nlsq.robust_loss import cost_tier, take_cost

            engine_cost, other_cost = take_cost(het_result), take_cost(other)
            neither_eligible = False
            if nlsq_cfg.loss == "linear" or (engine_cost is None and other_cost is None):
                # linear, or neither fit reported a configured cost: the sum of squares
                keep_other = _escape_keeps_candidate(het_result.chi_squared, other.chi_squared)
            else:
                # A finite cost ranks first, an unscored (valid) fit second, an ineligible one
                # last; two finite costs compare by value.
                engine_tier, other_tier = cost_tier(engine_cost), cost_tier(other_cost)
                if engine_tier != other_tier:
                    keep_other = other_tier < engine_tier
                elif engine_tier == 0:
                    keep_other = _escape_keeps_candidate(
                        float(engine_cost or 0.0), float(other_cost or 0.0)
                    )
                else:  # both ineligible: the engine result stays, failed below
                    keep_other = False
                neither_eligible = engine_tier == other_tier == 2
            _get_logger(__name__).info(
                "Single-angle fit: engine route chi^2=%.6e, fit_nlsq_multi_phi chi^2=%.6e; "
                "keeping %s.",
                het_result.chi_squared,
                other.chi_squared,
                "fit_nlsq_multi_phi" if keep_other else "the engine route",
            )
            if keep_other:
                het_result = other
            if neither_eligible:
                # No fit has a finite configured cost: the outward result is failed.
                het_result.convergence_status = "failed"
        except Exception as _other_exc:  # the engine-route result is still valid
            _get_logger(__name__).warning(
                "Single-angle fit_nlsq_multi_phi comparison failed (%s: %s); "
                "keeping the engine-route result.",
                type(_other_exc).__name__,
                _other_exc,
            )
    from xpcsjax.optimization.nlsq.robust_loss import take_cost as _drop_cost

    _drop_cost(het_result)  # the private ranking cost never leaves the dispatcher
    if _stratified_ls_fallback and het_result.nlsq_diagnostics is not None:
        het_result.nlsq_diagnostics["stratified_ls_fallback"] = True
    # Actionable hint: a failed joint fit with no global escape enabled is the
    # case the CMA-ES escape exists to rescue (C044). Best-effort, diagnostic-only.
    log_enable_escape_hint(het_result, nlsq_cfg)
    _safe_log_heterodyne_completion(het_result, model, len(phi))
    return het_result


# Ensure fit_nlsq joins whatever __all__ the verbatim port already defined
try:
    __all__  # type: ignore[name-defined]  # noqa: B018 - existence probe for __all__
except NameError:
    __all__ = []
if "fit_nlsq" not in __all__:
    __all__.append("fit_nlsq")
