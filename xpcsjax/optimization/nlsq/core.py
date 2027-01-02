"""NLSQ trust-region solver: the primary optimization method for homodyne.

NLSQ-package-based trust-region nonlinear least squares solver for the scaled
optimization process. This is the primary optimization method, providing fast,
reliable parameter estimation for homodyne analysis.

xpcsjax owns the strategy around this solve (memory-aware routing, the
anti-degeneracy controller, CMA-ES escape, LHS multistart, bounds/transforms,
and chunking); the upstream NLSQ package owns the ``CurveFit`` JIT cache,
``curve_fit()``, and the trust-region (Levenberg-Marquardt) solve itself.

Core equation: ``c₂(φ, t₁, t₂) = 1 + contrast × [c₁(φ, t₁, t₂)]²``.

Key features
------------
- NLSQ trust-region solver (TRF / Levenberg-Marquardt) for robust optimization.
- JAX JIT compilation for high performance.
- Intelligent error recovery with a 3-attempt retry strategy (T022-T024).
- Compatible with the existing ``ParameterSpace`` and ``FitResult`` classes.
- HPC-optimized for 36/128-core CPU nodes.
- CPU-only (no GPU support).
- Dataset size-aware optimization strategies.

Notes
-----
Performance (validated T036-T041): parameter recovery accuracy 2-14% on core
parameters; sub-linear time scaling (~1.5 s for 500-9,375 point datasets);
numerical stability <4% deviation across initial conditions; throughput
317-5,977 points/second; 100% convergence rate across validation tests.
Scientifically validated (7/7 tests passed) and production-ready with error
recovery. This module migrated from Optimistix to the NLSQ package; the
``NLSQWrapper`` provides a unified interface with error recovery and maintains
backward API compatibility.

References
----------
- NLSQ package: https://github.com/imewei/NLSQ
- Validation report: ``SCIENTIFIC_VALIDATION_REPORT.md``
- Production report: ``PRODUCTION_READINESS_REPORT.md``
"""

from __future__ import annotations

import copy
import math
import types
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np

from xpcsjax.config.instrument_settings import NO_GAP_KERNEL_ARG, InstrumentSettingsError
from xpcsjax.config.types import PARAMETER_NAME_MAPPING, coerce_finite_float, dict_section
from xpcsjax.optimization.exceptions import AntiDegeneracyConfigError
from xpcsjax.optimization.nlsq.chunked_gls import approximation_markers
from xpcsjax.optimization.nlsq.covariance import finalize_covariance
from xpcsjax.optimization.nlsq.data_prep import require_single_time_axis, sigma_on_data_grid
from xpcsjax.optimization.nlsq.nlsq_settings import diagnostics_flag, extract_nlsq_settings
from xpcsjax.optimization.nlsq.robust_loss import host_cost, take_cost

# JAX imports with fallback
F = TypeVar("F", bound=Callable[..., Any])

try:
    import jax.numpy as jnp
    from jax import grad, jit, vmap

    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    jnp: types.ModuleType = np  # type: ignore[no-redef]

    def jit(f: F) -> F:  # type: ignore[no-redef]  # noqa: UP047
        """Identity fallback for ``jax.jit`` when JAX is unavailable."""
        return f

    def vmap(f: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        """Identity fallback for ``jax.vmap`` when JAX is unavailable."""
        return f

    def grad(f: Callable[..., Any]) -> Callable[..., Any]:  # type: ignore[misc]
        """Zero-gradient fallback for ``jax.grad`` when JAX is unavailable."""
        return lambda x: np.zeros_like(x)


# Core homodyne imports
try:
    from xpcsjax.config.manager import ConfigManager
    from xpcsjax.config.parameter_registry import AnalysisMode
    from xpcsjax.core.fitting import ParameterSpace
    from xpcsjax.utils.logging import get_logger, log_performance

    HAS_CORE_MODULES = True
except ImportError:
    HAS_CORE_MODULES = False
    import logging
    from collections.abc import Mapping
    from logging import Logger, LoggerAdapter

    def get_logger(
        name: str | None = None, *, context: Mapping[str, Any] | None = None
    ) -> Logger | LoggerAdapter[Logger]:
        """Stdlib-logging fallback for ``get_logger`` when core modules are absent."""
        return logging.getLogger(name or __name__)

    def log_performance(
        logger: Logger | LoggerAdapter[Logger] | None = None,
        level: int = logging.INFO,
        threshold: float = 0.0,
    ) -> Callable[[F], F]:
        """No-op fallback for the ``log_performance`` decorator when core modules are absent."""

        def decorator(func: F) -> F:
            return func

        return decorator


# Optional ParameterManager import (Phase 4.2)
try:
    from xpcsjax.config.parameter_manager import ParameterManager

    HAS_PARAMETER_MANAGER = True
except ImportError:
    HAS_PARAMETER_MANAGER = False
    ParameterManager = None  # type: ignore[assignment,misc]

# NLSQWrapper import for legacy implementation
try:
    from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

    HAS_NLSQ_WRAPPER = True
except ImportError:
    HAS_NLSQ_WRAPPER = False
    NLSQWrapper = None  # type: ignore[assignment,misc]

# Results module import (for return type)
try:
    from xpcsjax.optimization.nlsq.results import OptimizationResult

    HAS_RESULTS_MODULE = True
except ImportError:
    HAS_RESULTS_MODULE = False
    OptimizationResult = None  # type: ignore[assignment,misc]

# NLSQAdapter import for new CurveFit-based implementation
try:
    from xpcsjax.optimization.nlsq.adapter import (
        AdapterConfig,
        NLSQAdapter,
        is_adapter_available,
    )

    HAS_NLSQ_ADAPTER = is_adapter_available()
except ImportError:
    HAS_NLSQ_ADAPTER = False
    NLSQAdapter = None  # type: ignore[assignment,misc]
    AdapterConfig = None  # type: ignore[assignment,misc]

# Multi-start optimization import
try:
    from xpcsjax.optimization.nlsq.multistart import (
        MIXED_LATIN_HYPERCUBE,
        MultiStartConfig,
        MultiStartResult,
        SingleStartResult,
        run_multistart_nlsq,
    )

    HAS_MULTISTART = True
except ImportError:
    HAS_MULTISTART = False
    MIXED_LATIN_HYPERCUBE = ""
    MultiStartConfig = MultiStartResult = SingleStartResult = None  # type: ignore[assignment,misc]
    run_multistart_nlsq = None  # type: ignore[assignment]

# CMA-ES global optimization import
try:
    from xpcsjax.optimization.nlsq.cmaes_wrapper import (
        CMAES_AVAILABLE,
        CMAESResult,
        CMAESWrapper,
        CMAESWrapperConfig,
        fit_with_cmaes,
        ranked_pair,
    )

    HAS_CMAES = CMAES_AVAILABLE
except ImportError:
    HAS_CMAES = False
    CMAESWrapper = CMAESWrapperConfig = CMAESResult = None  # type: ignore[assignment,misc]
    fit_with_cmaes = None  # type: ignore[assignment]
    ranked_pair = None  # type: ignore[assignment]

# CPU threading configuration (FR-005, T026)
try:
    from xpcsjax.device.cpu import configure_cpu_threading

    HAS_CPU_CONFIG = True
except ImportError:
    HAS_CPU_CONFIG = False
    configure_cpu_threading = None  # type: ignore[assignment]

# Anti-degeneracy controller import
try:
    from xpcsjax.optimization.nlsq.anti_degeneracy_controller import (
        AntiDegeneracyController,
    )

    HAS_ANTI_DEGENERACY = True
except ImportError:
    HAS_ANTI_DEGENERACY = False
    AntiDegeneracyController = None  # type: ignore[assignment,misc]

# Export NLSQ availability for tests and external code
NLSQ_AVAILABLE = HAS_NLSQ_WRAPPER and JAX_AVAILABLE

logger = get_logger(__name__)

# Default sigma used when experimental uncertainties are not provided.
# Applied at lines ~715 and ~1775 when creating placeholder sigma arrays.
# Used in auto-skip normalization to undo the 1/sigma^2 chi2 inflation.
_DEFAULT_SIGMA = 0.01
# Relative slack of the warm-start-against-start cost comparison (as the streaming guard's).
_START_COST_RTOL = 1e-9


class NLSQResult:
    """Result container for NLSQ optimization compatible with FitResult."""

    def __init__(
        self,
        parameters: dict[str, float],
        parameter_errors: dict[str, float],
        chi_squared: float,
        reduced_chi_squared: float,
        success: bool,
        message: str,
        n_iterations: int,
        optimization_time: float,
        method: str = "nlsq",
    ):
        self.parameters = parameters
        self.parameter_errors = parameter_errors
        self.chi_squared = chi_squared
        self.reduced_chi_squared = reduced_chi_squared
        self.success = success
        self.message = message
        self.n_iterations = n_iterations
        self.optimization_time = optimization_time
        self.method = method


@log_performance(threshold=1.0)
def _check_regularization_mode(config: Any) -> None:
    """Reject a bad ``regularization.mode`` before any route or fallback handler runs."""
    from xpcsjax.optimization.nlsq.anti_degeneracy_controller import _resolve_regularization_mode

    settings = extract_nlsq_settings(config.config if hasattr(config, "config") else config)
    anti_degeneracy = dict_section(settings, "anti_degeneracy")
    _resolve_regularization_mode(dict_section(anti_degeneracy, "regularization"))


def check_loss_name(config: Any) -> None:
    """Reject an unknown ``optimization.nlsq.loss`` before any route or fallback handler runs."""
    from xpcsjax.optimization.nlsq.config import resolve_loss_name

    settings = extract_nlsq_settings(config.config if hasattr(config, "config") else config)
    resolve_loss_name(settings.get("loss"))


def fit_nlsq_jax(
    data: dict[str, Any],
    config: ConfigManager,
    initial_params: dict[str, float] | None = None,
    per_angle_scaling: bool = True,  # REQUIRED: per-angle is physically correct
    use_adapter: bool = False,  # Experimental: use NLSQAdapter (CurveFit) instead of NLSQWrapper
    _skip_global_selection: bool = False,  # Internal: skip global opt check (for fallback)
    *,
    on_iteration: Callable[[int, float], None] | None = None,
    _rank_cost: bool = False,  # Internal: multistart workers read the data-only cost
) -> OptimizationResult:
    """NLSQ trust-region nonlinear least squares optimization with per-angle scaling.

    Uses NLSQ package (github.com/imewei/NLSQ) for trust-region optimization.

    Experimental NLSQAdapter with CurveFit class available for
    improved JIT caching and automatic workflow selection. Set use_adapter=True
    to enable (default is False, uses NLSQWrapper).

    Primary optimization method implementing the scaled optimization process:
    c₂(φ,t₁,t₂) = 1 + contrast × [c₁(φ,t₁,t₂)]²

    Parameters
    ----------
    data : dict
        XPCS experimental data. Accepts two formats:

        **Format 1 (CLI/loader format)**:
        - 'phi_angles_list': phi angle array (mapped to 'phi')
        - 'c2_exp': experimental correlation data (n_phi, n_t1, n_t2) (mapped to 'g2')
        - 't1': first delay time array
        - 't2': second delay time array
        - 'wavevector_q_list': q-vector array (first element extracted as scalar 'q')
        - 'sigma': (optional) uncertainty array, defaults to 0.01 * ones_like(g2)
        - 'L': (optional) stator-rotor gap (rheology) or sample-detector distance (standard XPCS), defaults to config value or 2000000 Å (200 µm, typical rheology-XPCS gap)
        - 'dt': (optional) time step, defaults to config value or None

        **Format 2 (Direct format)**:
        - 'phi': phi angle array
        - 'g2': experimental correlation data (n_phi, n_t1, n_t2)
        - 't1': first delay time array
        - 't2': second delay time array
        - 'q': wavevector magnitude (scalar)
        - 'sigma': (optional) uncertainty array
        - 'L': (optional) stator-rotor gap or sample-detector distance [Å]
        - 'dt': (optional) time step [s]

    config : ConfigManager
        Configuration manager with optimization settings
    initial_params : dict, optional
        Initial parameter guesses. If None, uses defaults from config.
    per_angle_scaling : bool, default=True
        MUST be True. Per-angle contrast/offset parameters are physically correct as each
        scattering angle has different optical properties and detector responses.
        Legacy scalar mode (False) is no longer supported (removed Nov 2025).
    use_adapter : bool, default=False
        EXPERIMENTAL: If True, use NLSQAdapter with NLSQ's CurveFit
        class for improved JIT caching and automatic workflow selection.
        On failure or collapse, try NLSQWrapper with the original settings.
        Keep a collapsed adapter result if the wrapper fails or drops chunks.
        If False (default), use the stable NLSQWrapper implementation.

    Notes
    -----
    **Global Optimization Selection:**
    This function serves as the unified entry point for NLSQ optimization.
    When called, it first checks for global optimization methods:

    1. If ``cmaes.enable: true`` → delegates to ``fit_nlsq_cmaes()``
    2. If ``multi_start.enable: true`` → delegates to ``fit_nlsq_multistart()``
    3. Otherwise → runs local trust-region optimization

    The CMA-ES function will fall back to multi-start (if enabled) when the
    scale ratio is below the threshold, implementing the full fallback chain.

    Returns
    -------
    OptimizationResult
        Optimization result with parameters, uncertainties, and diagnostics

    Raises
    ------
    ImportError
        If NLSQ package is not available
    ValueError
        If data validation fails, or if ``config``'s
        ``initial_parameters.fixed_parameters`` / ``active_parameters``
        names an unrecognized or scaling parameter, or leaves zero free
        physical parameters (see
        :func:`~xpcsjax.optimization.nlsq.parameter_utils.resolve_optimized_physical_parameters`).
    """
    check_loss_name(config)
    _check_regularization_mode(config)

    # Determine which backend to use
    _use_adapter = use_adapter and HAS_NLSQ_ADAPTER

    # Before the delegations and the normaliser, which read a grid's axes as t1[:, 0], t2[0, :].
    # Only the adapter reads one (t1, t2) per observation; if it declines, the wrapper's own
    # entry check then reads the same rows as a grid and raises.
    require_single_time_axis(data, pointwise=_use_adapter)

    if _use_adapter:
        logger.debug("Using NLSQAdapter (CurveFit class) for optimization")
    else:
        if use_adapter and not HAS_NLSQ_ADAPTER:
            logger.warning("NLSQAdapter requested but not available, falling back to NLSQWrapper")
        if not HAS_NLSQ_WRAPPER:
            raise ImportError(
                "NLSQWrapper is required for NLSQ optimization. "
                "Ensure xpcsjax.optimization.nlsq_wrapper is available.",
            )

    logger.info("=" * 60)
    logger.info("NLSQ OPTIMIZATION")
    logger.info("=" * 60)

    # Track whether sigma was provided or auto-generated (affects chi-squared interpretation)
    _sigma_is_default = isinstance(data, dict) and "sigma" not in data

    # ==========================================================================
    # Global Optimization Selection
    # Priority: CMA-ES > Multi-Start > Local Optimization
    # ==========================================================================
    if not _skip_global_selection:
        # Handle both ConfigManager objects and plain dicts
        config_dict: dict[str, Any] = config.config if hasattr(config, "config") else config  # type: ignore[assignment]
        nlsq_dict = extract_nlsq_settings(config_dict)

        # CMA-ES has highest priority (for multi-scale problems)
        cmaes_dict = dict_section(nlsq_dict, "cmaes")
        if cmaes_dict.get("enable", False):
            if HAS_CMAES:
                logger.info("CMA-ES enabled, delegating to fit_nlsq_cmaes")
                if on_iteration is not None:
                    logger.warning(
                        "on_iteration callback is ignored on the CMA-ES path "
                        "(fit_nlsq_cmaes has no per-iteration hook)."
                    )
                cmaes_result = fit_nlsq_cmaes(
                    data=data,
                    config=config,
                    initial_params=initial_params,
                    per_angle_scaling=per_angle_scaling,
                )
                cmaes_result.sigma_is_default = _sigma_is_default
                return cmaes_result
            logger.warning(
                "[CMA-ES] Enabled in config but not available (evosax not installed). "
                "Install with: pip install nlsq[evosax]. "
                "Falling back to multi-start or local optimization."
            )

        # Multi-start is second priority
        multi_start_dict = dict_section(nlsq_dict, "multi_start")
        if multi_start_dict.get("enable", False):
            if HAS_MULTISTART:
                logger.info("Multi-start enabled, delegating to fit_nlsq_multistart")
                if on_iteration is not None:
                    logger.warning(
                        "on_iteration callback is ignored on the multi-start path "
                        "(fit_nlsq_multistart has no per-iteration hook)."
                    )
                multistart_result = fit_nlsq_multistart(
                    data=data,
                    config=config,
                    initial_params=initial_params,
                    per_angle_scaling=per_angle_scaling,
                )
                ms_result = multistart_result.to_optimization_result()
                ms_result.sigma_is_default = _sigma_is_default
                return ms_result
            logger.warning(
                "[Multi-Start] Enabled in config but not available. "
                "Falling back to local optimization."
            )

        logger.debug("No global optimization enabled, using local optimization")

    # Performance Optimization (Spec 001 - FR-005, T026): Configure CPU threading for HPC
    if HAS_CPU_CONFIG:
        try:
            cpu_config = configure_cpu_threading()
            logger.debug(
                f"CPU threading configured: {cpu_config.get('threads_configured', 'auto')} threads"
            )
        except (OSError, RuntimeError, AttributeError) as e:
            logger.debug(f"CPU threading configuration skipped: {e}")

    # Determine analysis mode
    analysis_mode = _get_analysis_mode(config)
    logger.info(f"Analysis mode: {analysis_mode}")
    logger.info(f"Per-angle scaling: {per_angle_scaling}")

    # Set up initial parameters
    per_angle_scaling_initial: dict[str, list[float]] | None = None
    if initial_params is None:
        # Try to load from config first (pass data for contrast/offset estimation)
        initial_params_temp, per_angle_scaling_initial_temp = _load_initial_params_from_config(
            config, analysis_mode, data
        )
        initial_params = initial_params_temp
        per_angle_scaling_initial = per_angle_scaling_initial_temp
        if initial_params is None:
            initial_params = _get_default_initial_params(analysis_mode)
            scaling_unset = True
            logger.info("Using default initial parameters")
        else:
            scaling_unset = bool(config.config["initial_parameters"].get("_scaling_unset"))
            logger.info("Using initial parameters from configuration")
        if scaling_unset and data is not None:
            contrast_est, offset_est = _estimate_contrast_offset_from_data(data)
            initial_params["contrast"] = contrast_est
            initial_params["offset"] = offset_est
    else:
        # Make a copy so we don't mutate caller-provided dict
        initial_params = initial_params.copy()
        per_angle_scaling_initial_pop = initial_params.pop("per_angle_scaling", None)
        if isinstance(per_angle_scaling_initial_pop, dict):
            per_angle_scaling_initial = per_angle_scaling_initial_pop
        else:
            per_angle_scaling_initial = None

    # Convert initial params dict to array
    x0 = _params_to_array(initial_params, analysis_mode)

    # Set up parameter bounds
    # FIX: Use ParameterManager to load bounds from config (including custom user bounds)
    if HAS_PARAMETER_MANAGER:
        # Handle both ConfigManager objects and plain dicts
        if hasattr(config, "config"):
            config_dict_for_pm: Any = config.config  # ConfigManager object
        else:
            config_dict_for_pm = config  # Already a dict

        # Use ParameterManager to get bounds from config (properly loads custom bounds)
        param_manager = ParameterManager(
            config_dict=config_dict_for_pm, analysis_mode=analysis_mode
        )
        param_names = _get_param_names(analysis_mode)
        bounds_list = param_manager.get_parameter_bounds(param_names)
        # Convert ParameterManager format (list of dicts) to _bounds_to_arrays format (dict of tuples)
        bounds_dict = {b["name"]: (b["min"], b["max"]) for b in bounds_list}
    else:
        # Fallback to ParameterSpace with hardcoded defaults (for backward compatibility)
        param_space = ParameterSpace()
        bounds_dict = _get_parameter_bounds(analysis_mode, param_space)

    lower_bounds, upper_bounds = _bounds_to_arrays(bounds_dict, analysis_mode)
    bounds = (lower_bounds, upper_bounds)

    resolved_physical = None
    if HAS_PARAMETER_MANAGER:
        from xpcsjax.optimization.nlsq.parameter_utils import (
            resolve_optimized_physical_parameters,
        )

        physical_names = _get_physical_param_names(analysis_mode)
        full_names = _get_param_names(analysis_mode)
        physical_idx = np.array([full_names.index(name) for name in physical_names])
        resolved_physical = resolve_optimized_physical_parameters(
            param_manager,
            physical_names,
            values_full=np.asarray(x0)[physical_idx],
            lower_full=np.asarray(lower_bounds)[physical_idx],
            upper_full=np.asarray(upper_bounds)[physical_idx],
            scaling_lower=np.asarray(lower_bounds)[:2],
            scaling_upper=np.asarray(upper_bounds)[:2],
        )

    # Convert data dict to object if needed (NLSQWrapper expects object attributes)
    data = _normalize_data_to_object(data, config, logger)

    diagnostics_enabled = _is_nlsq_diagnostics_enabled(config)
    shear_transform_cfg = _extract_shear_transform_config(config)

    # ==========================================================================
    # T021-T024: Fallback mechanism from NLSQAdapter to NLSQWrapper
    # ==========================================================================
    from xpcsjax.optimization.nlsq.results import (
        STRUCTURED_MISFIT_MESSAGE,
        fit_has_structured_misfit,
        fit_lost_diffusion_term,
        flag_unexplained_fit,
        warn_poor_fit,
    )

    def judge(fit: OptimizationResult, *, warn: bool) -> tuple[bool, bool]:
        """Correct the label; return whether the fit explains the data and lost its diffusion."""
        n_physical = len(_get_physical_param_names(analysis_mode))
        flag_unexplained_fit(
            fit,
            getattr(data, "g2", None),
            diffusion_lost=fit_lost_diffusion_term(fit, n_physical, data.t1, data.dt),
            structured_misfit=fit_has_structured_misfit(fit, n_physical, data),
            warn=warn,
        )
        diagnostics = fit.nlsq_diagnostics or {}
        return diagnostics.get("explains_data", True), "diffusion_term_lost" in diagnostics

    def finish(fit: OptimizationResult) -> OptimizationResult:
        fit.sigma_is_default = _sigma_is_default
        _log_optimization_results(fit, analysis_mode, per_angle_scaling, logger)
        return fit

    collapsed_adapter: OptimizationResult | None = None
    adapter_error: Exception | None = None
    fallback_occurred = False
    result: Any  # Will be OptimizationResult from either adapter or wrapper

    # Create optimizer and run optimization
    if _use_adapter:
        # NLSQAdapter.fit() has neither a ``sigma`` nor an ``on_iteration``
        # parameter and never divides by sigma (it reads ``data.sigma`` only
        # afterwards, to label the result), unlike the NLSQWrapper.fit() path
        # used below when use_adapter=False. Silently dropping a caller's uncertainty
        # weighting would return materially different fitted parameters with
        # no indication why; warn loudly instead of building adapter-side
        # support for this experimental opt-in path.
        # NOTE: ``data`` was rebound to a normalized OBJECT (attributes, not a
        # dict) by ``_normalize_data_to_object`` a few lines above, so this
        # must use ``getattr`` -- ``data.get(...)`` would raise AttributeError.
        # ``_normalize_data_to_object`` ALWAYS sets ``.sigma`` (defaulting to a
        # uniform value when the caller didn't supply one), so a plain
        # not-None check would fire on every call; only warn when sigma is
        # genuinely heteroscedastic (the case that's actually dropped).
        _sigma_arr = getattr(data, "sigma", None)
        if _sigma_arr is not None:
            _sigma_np = np.asarray(_sigma_arr)
            # The wrapper's test for uniform sigma (wrapper.py).
            _has_sigma = not np.isclose(_sigma_np.min(), _sigma_np.max(), atol=0.0)
        else:
            _has_sigma = False
        # NLSQAdapter.fit() accepts these two but never reads them.
        _has_shear_transforms = any(
            bool(v) for k, v in (shear_transform_cfg or {}).items() if k.startswith("enable_")
        )
        _has_per_angle_initial = bool(per_angle_scaling_initial)
        if (
            _has_sigma
            or on_iteration is not None
            or _has_shear_transforms
            or _has_per_angle_initial
        ):
            _dropped = [
                name
                for name, present in (
                    ("sigma weighting", _has_sigma),
                    ("on_iteration callback", on_iteration is not None),
                    ("shear_transforms", _has_shear_transforms),
                    ("per-angle scaling initial values", _has_per_angle_initial),
                )
                if present
            ]
            logger.warning(
                "use_adapter=True (NLSQAdapter path) does not support %s; "
                "the adapter ignores it, but a wrapper fallback may use it. Use use_adapter=False "
                "(NLSQWrapper, the default) if this is required.",
                " or ".join(_dropped),
            )
        # T021: Try NLSQAdapter first with CurveFit class
        try:
            adapter_config = AdapterConfig(
                enable_cache=True,
                enable_jit=True,
                enable_recovery=True,
                enable_stability=True,
                goal="quality",  # XPCS requires precision
            )
            adapter = NLSQAdapter(config=adapter_config)
            logger.debug("Attempting optimization with NLSQAdapter")

            result = adapter.fit(
                data=data,
                config=config,
                initial_params=x0,  # type: ignore[arg-type]
                bounds=bounds,  # type: ignore[arg-type]
                analysis_mode=analysis_mode,
                per_angle_scaling=per_angle_scaling,
                diagnostics_enabled=diagnostics_enabled,
                shear_transforms=shear_transform_cfg,
                per_angle_scaling_initial=per_angle_scaling_initial,
                resolved_physical=resolved_physical,
            )

            # adapter.fit() catches internal solver/model failures itself and
            # returns a failed OptimizationResult (device_info["error"] set)
            # instead of raising -- re-raise here so the except block below
            # (the intended NLSQAdapter -> NLSQWrapper fallback trigger)
            # actually fires for those failures too, not just for exceptions
            # that escape adapter.fit() uncaught.
            if result.device_info.get("error"):
                raise RuntimeError(
                    f"NLSQAdapter internal solver failure: {result.device_info['error']}"
                )

            # Judge the adapter once, silently until we know which fit survives.
            _explains_data, _diffusion_lost = judge(result, warn=False)
            if not _explains_data or _diffusion_lost:
                collapsed_adapter = result
                raise RuntimeError("NLSQAdapter fit collapsed")
            if not _rank_cost and "structured_misfit" in (result.nlsq_diagnostics or {}):
                logger.warning(STRUCTURED_MISFIT_MESSAGE)  # kept: no fallback for this one

            # T023: Add fallback_occurred to device_info (adapter succeeded)
            result.device_info["fallback_occurred"] = False
            result.device_info["fallback_reason"] = None
            logger.info("NLSQAdapter optimization succeeded")

        except (
            ValueError,
            RuntimeError,
            TypeError,
            AttributeError,
            OSError,
            MemoryError,
        ) as e:
            # T022: Log WARNING when fallback occurs
            adapter_error = e
            logger.warning("NLSQAdapter failed, falling back to NLSQWrapper: %s", e)
            fallback_occurred = True
            # Fall through to wrapper below

    # Use NLSQWrapper if: (1) use_adapter=False, or (2) adapter failed
    if not _use_adapter or fallback_occurred:
        try:
            # Use legacy NLSQWrapper
            # Note: enable_recovery=True provides automatic error recovery
            wrapper = NLSQWrapper(enable_large_dataset=True, enable_recovery=True)
            logger.debug("Attempting optimization with NLSQWrapper")

            result = wrapper.fit(
                data=data,
                config=config,
                initial_params=x0,  # type: ignore[arg-type]
                bounds=bounds,  # type: ignore[arg-type]
                analysis_mode=analysis_mode,
                per_angle_scaling=per_angle_scaling,
                diagnostics_enabled=diagnostics_enabled,
                shear_transforms=shear_transform_cfg,
                per_angle_scaling_initial=per_angle_scaling_initial,
                on_iteration=on_iteration,
                resolved_physical=resolved_physical,
                rank_cost=_rank_cost,
            )

            # The routes can use different weights. Never rank their costs.
            if collapsed_adapter is not None and result.convergence_status in ("failed", "partial"):
                raise RuntimeError(f"NLSQWrapper returned {result.convergence_status}")

            # T023: Add fallback info to device_info. The wrapper may have
            # recorded a fallback of its own (streaming), which must survive.
            result.device_info["adapter"] = "NLSQWrapper"
            reasons = [
                str(adapter_error) if adapter_error else None,
                result.device_info.get("fallback_reason"),
            ]
            result.device_info["fallback_occurred"] = fallback_occurred or bool(
                result.device_info.get("fallback_occurred")
            )
            result.device_info["fallback_reason"] = "; ".join(r for r in reasons if r) or None
            if fallback_occurred:
                logger.info("NLSQWrapper fallback optimization succeeded")
            else:
                logger.info("NLSQWrapper optimization succeeded")

        except Exception as wrapper_error:
            if collapsed_adapter is not None:
                logger.warning(
                    "NLSQWrapper fallback failed; keeping collapsed adapter fit: %s", wrapper_error
                )
                result = collapsed_adapter
                result.device_info.update(
                    fallback_occurred=True,
                    fallback_reason=str(adapter_error),
                    wrapper_error=str(wrapper_error),
                )
                if not _rank_cost:
                    warn_poor_fit(
                        logger,
                        result.reduced_chi_squared,
                        explains_data=_explains_data,
                        diffusion_lost=_diffusion_lost,
                    )
                return finish(result)
            if isinstance(wrapper_error, AntiDegeneracyConfigError) or not isinstance(
                wrapper_error,
                (ValueError, RuntimeError, TypeError, AttributeError, OSError, MemoryError),
            ):
                raise
            # A per_angle_mode / constant_scaling_threshold rejection is a config error
            # (same string guard as the CMA-ES path), not a solver failure.
            if isinstance(wrapper_error, ValueError) and (
                "per_angle_mode" in str(wrapper_error)
                or "constant_scaling_threshold" in str(wrapper_error)
            ):
                raise
            # T024: Both adapter and wrapper failed - return failed result
            logger.error(
                "Both NLSQAdapter and NLSQWrapper failed: adapter=%s, wrapper=%s",
                adapter_error,
                wrapper_error,
            )
            from xpcsjax.optimization.nlsq.parameter_utils import failed_fit_vector

            failed_params, failed_unc = failed_fit_vector(np.asarray(x0), resolved_physical)
            n_params = failed_params.size
            # No solve happened: free uncertainties are UNKNOWN (NaN + placeholder
            # flag), never a zeros/identity sentinel; held ones are zero.
            result = OptimizationResult(
                parameters=failed_params,
                uncertainties=failed_unc,
                covariance=np.full((n_params, n_params), np.nan),
                chi_squared=float("inf"),
                reduced_chi_squared=float("inf"),
                convergence_status="failed",
                iterations=0,
                execution_time=0.0,
                device_info={
                    "device": "cpu",
                    "adapter": "NLSQWrapper",
                    "fallback_occurred": fallback_occurred,
                    "fallback_reason": str(adapter_error) if adapter_error else None,
                    "wrapper_error": str(wrapper_error),
                },
                recovery_actions=[],
                quality_flag="poor",
                nlsq_diagnostics={"covariance_is_placeholder": True},
            )

    if not _use_adapter or fallback_occurred:
        judge(result, warn=not _rank_cost)
    return finish(result)


def _log_optimization_results(
    result: Any,
    analysis_mode: AnalysisMode,
    per_angle_scaling: bool,
    logger: Any,
) -> None:
    """Log optimization results including parameters and uncertainties.

    Pure logging function — reads from result but does not modify state.
    """
    logger.info("=" * 60)
    logger.info("NLSQ OPTIMIZATION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Status: {'SUCCESS' if result.success else 'FAILED'}")
    logger.info(f"Iterations: {result.iterations}")
    logger.info(f"Execution time: {result.execution_time:.3f}s")
    logger.info(f"chi2 = {result.chi_squared:.6e}")
    logger.info(f"Reduced chi2 = {result.reduced_chi_squared:.6f}")

    if hasattr(result, "parameters") and result.parameters is not None:
        physical_param_names = _get_physical_param_names(analysis_mode)
        n_physical = len(physical_param_names)
        n_params = len(result.parameters)

        # Canonical scaling-first layout [scaling_head | physics_tail]:
        #   constant   -> n_params == n_physical               (head = 0)
        #   averaged   -> n_params == 2 + n_physical           (head = [c, o])
        #   individual -> n_params == 2*n_phi + n_physical     (head = 2*n_phi)
        # Physics is ALWAYS the tail, so log the physical params sliced from the
        # TAIL (not the head). The previous ``n_params > (2 + n_physical)`` gate
        # mislabeled averaged (== branch) and constant (physics-only) by falling
        # through to the [contrast, offset, ...]-prefixed param-name table.
        scaling_head = n_params - n_physical
        if per_angle_scaling and scaling_head >= 0 and scaling_head % 2 == 0 and n_params > 0:
            n_angles = scaling_head // 2

            if n_angles == 0:
                logger.info("Fitted parameters (constant per-angle scaling, frozen):")
            else:
                logger.info(
                    f"Fitted parameters (per-angle scaling: {n_angles} "
                    f"{'averaged pair' if n_angles == 1 else 'angles'}):"
                )
            logger.info("  Physical parameters:")
            physical_start_idx = scaling_head  # physics is the TAIL

            unc_array = result.uncertainties if hasattr(result, "uncertainties") else None
            unc_size = len(unc_array) if unc_array is not None else 0
            if unc_array is not None and unc_size != n_params:
                logger.warning(
                    f"Uncertainty array size mismatch: expected {n_params}, got {unc_size}."
                )
                unc_array = None

            for i, name in enumerate(physical_param_names):
                idx = physical_start_idx + i
                param_val = result.parameters[idx]
                unc_val = unc_array[idx] if unc_array is not None and idx < len(unc_array) else 0.0
                logger.info(f"    {name}: {param_val:.6g} +/- {unc_val:.6g}")

            if n_angles > 0:
                contrast_vals = result.parameters[:n_angles]
                offset_vals = result.parameters[n_angles : 2 * n_angles]
                logger.info(
                    f"  Mean scaling: contrast={np.nanmean(contrast_vals):.4f}, "
                    f"offset={np.nanmean(offset_vals):.4f}"
                )
        else:
            param_names = _get_param_names(analysis_mode)
            n_display = min(len(param_names), n_params)
            logger.info("Fitted parameters:")
            for i in range(n_display):
                param_val = result.parameters[i]
                unc_val = (
                    result.uncertainties[i]
                    if hasattr(result, "uncertainties")
                    and result.uncertainties is not None
                    and i < len(result.uncertainties)
                    else 0.0
                )
                logger.info(f"  {param_names[i]}: {param_val:.6g} +/- {unc_val:.6g}")

    logger.info("=" * 60)


def _resolve_gap_for_local_fit(
    config: Any, explicit: Any = None, analysis_mode: Any = None
) -> float:
    """Return the gap ``L`` for the local fit.

    ``L`` is the Couette gap of the rheometer, so it is read from the configuration only. A data
    ``L`` (``explicit``) is never used: a value that differs from the configured gap is logged and
    ignored. ``analysis_mode``, when given, replaces the mode read from ``config``.

    ``laminar_flow`` requires a finite ``analyzer_parameters.geometry.stator_rotor_gap`` > 0 and
    raises :class:`InstrumentSettingsError` naming it otherwise (old locations such as
    ``experimental_data.geometry.stator_rotor_gap`` or ``sample_detector_distance`` are reported,
    never used as a fallback). Every other mode returns ``NO_GAP_KERNEL_ARG``.
    """
    cfg = _config_mapping(config)
    # A caller-supplied mode (direct ``NLSQWrapper.fit``) outranks the config default. An
    # unreadable mode raises ``ValueError``: it must not read as a static "no gap" fit.
    mode = AnalysisMode(
        analysis_mode if analysis_mode is not None else cfg.get("analysis_mode", "static_isotropic")
    )
    if mode != AnalysisMode.LAMINAR_FLOW:
        return NO_GAP_KERNEL_ARG
    key = "analyzer_parameters.geometry.stator_rotor_gap"
    raw = _section(_section(cfg, "analyzer_parameters"), "geometry").get("stator_rotor_gap")
    structural = tuple(
        f"'{old}' is no longer read; use '{key}'"
        for old, present in (
            (
                "experimental_data.geometry.stator_rotor_gap",
                _section(_section(cfg, "experimental_data"), "geometry").get("stator_rotor_gap"),
            ),
            (
                "experimental_data.sample_detector_distance",
                _section(cfg, "experimental_data").get("sample_detector_distance"),
            ),
        )
        if present is not None
    )
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise InstrumentSettingsError((key,), (), structural)
    try:
        ok = (
            isinstance(raw, (int, float, np.integer, np.floating))
            and not isinstance(raw, (bool, np.bool_))
            and math.isfinite(raw)
            and raw > 0
        )
    except OverflowError:
        ok = False
    if not ok:
        raise InstrumentSettingsError(
            (), (f"{key}={raw!r} must be a finite number > 0",), structural
        )
    _warn_if_data_differs(key, float(raw), explicit)
    return float(raw)


def _config_mapping(config: Any) -> dict[str, Any]:
    """Return the config as a plain dict (a ``ConfigManager``'s ``.config``, or the dict itself)."""
    inner = getattr(config, "config", config)
    return inner if isinstance(inner, dict) else {}


def _section(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    """``mapping[key]`` when it is a dict, else an empty dict (a scalar section is not a crash)."""
    value = mapping.get(key)
    return value if isinstance(value, dict) else {}


def _warn_if_data_differs(key: str, configured: float, from_data: Any) -> None:
    """Log (never raise) when a value carried by the data differs from the configured one."""
    try:
        data_value = float(from_data)
    except (TypeError, ValueError, OverflowError):
        return
    if math.isfinite(data_value) and not math.isclose(data_value, configured, rel_tol=1e-9):
        logger.warning(
            "data value %r differs from the configured %s=%r; the configured value is used",
            data_value,
            key,
            configured,
        )


def _resolve_dt_for_local_fit(config: Any, from_data: Any = None) -> float:
    """Return the frame interval ``dt`` from ``analyzer_parameters.dt``.

    ``dt`` is read from the configuration only, never derived from the time spacing. A ``dt``
    carried by the data is checked against it: a difference is logged and the configured value
    is used. A missing or invalid value raises :class:`InstrumentSettingsError`.
    """
    key = "analyzer_parameters.dt"
    raw = _section(_config_mapping(config), "analyzer_parameters").get("dt")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise InstrumentSettingsError((key,), (), ())
    dt = math.nan
    # A number only: a bool or a numeric string is not a frame interval.
    ok = isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(
        raw, (bool, np.bool_)
    )
    if ok:
        try:
            dt = coerce_finite_float(raw, context=key)
            ok = dt > 0
        except (TypeError, ValueError):
            ok = False
    if not ok:
        raise InstrumentSettingsError((), (f"{key}={raw!r} must be a finite number > 0",), ())
    _warn_if_data_differs(key, dt, from_data)
    return dt


def _normalize_data_to_object(data: Any, config: Any, logger: Any) -> Any:
    """Normalize data dict to object with expected attributes for NLSQWrapper.

    Handles: key mapping (CLI→internal names), q extraction from wavevector_q_list,
    sigma generation, 2D→1D time vector extraction, L loading, dt loading.
    If data is already an object (not a dict), only validates sigma.
    """

    def _ensure_positive_sigma(obj: Any) -> None:
        if not hasattr(obj, "sigma"):
            return
        sigma_array = np.asarray(obj.sigma, dtype=np.float64)
        if not np.all(np.isfinite(sigma_array)):
            raise ValueError("sigma values must be finite")
        if np.any(sigma_array <= 0):
            raise ValueError("sigma values must be strictly positive")
        g2 = getattr(obj, "g2", None)
        # Pre-stratified data holds a flat g2 beside a full sigma grid.
        if g2 is not None and not hasattr(obj, "phi_flat"):
            sigma_array = sigma_on_data_grid(sigma_array, np.shape(g2))
        obj.sigma = sigma_array

    if isinstance(data, dict):

        class DataObject:
            pass

        data_obj = DataObject()

        # Map CLI data structure keys to NLSQWrapper expected names
        key_mapping = {
            "phi_angles_list": "phi",
            "c2_exp": "g2",
        }

        for key, value in data.items():
            mapped_key = key_mapping.get(key, key)
            setattr(data_obj, mapped_key, value)

        # Extract scalar q from wavevector_q_list if present
        if hasattr(data_obj, "wavevector_q_list"):
            q_list = np.atleast_1d(np.asarray(data_obj.wavevector_q_list))
            if q_list.size > 0:
                extracted_q = float(q_list[0])
                if not np.isfinite(extracted_q):
                    raise ValueError(
                        "wavevector_q_list[0] is not finite (NaN/inf); a "
                        "bad-pixel q-value must not silently reach the fit"
                    )
                data_obj.q = extracted_q
                logger.debug(f"Extracted q = {data_obj.q:.6f} from wavevector_q_list")

        # Validate q for finiteness regardless of source key: the block above
        # only covers CLI-format (wavevector_q_list); Direct-format callers
        # (data["q"]) reach data_obj.q via the generic key-copy loop above
        # and would otherwise bypass this guard entirely.
        if hasattr(data_obj, "q"):
            # atleast_1d + take-first mirrors the wavevector_q_list branch
            # above: a bare float() would raise an opaque TypeError (not the
            # intended ValueError) if a caller passes q as a list/array.
            q_val = float(np.atleast_1d(np.asarray(data_obj.q, dtype=float))[0])
            if not np.isfinite(q_val):
                raise ValueError(
                    "q is not finite (NaN/inf); a bad-pixel q-value must not silently reach the fit"
                )
            data_obj.q = q_val

        # Generate default sigma (uncertainty) if missing
        if not hasattr(data_obj, "sigma") and hasattr(data_obj, "g2"):
            g2_array = np.asarray(data_obj.g2)  # type: ignore[attr-defined]
            data_obj.sigma = _DEFAULT_SIGMA * np.ones_like(g2_array)  # type: ignore[attr-defined]
            data_obj.sigma_is_default = True  # type: ignore[attr-defined]
            logger.debug(f"Generated default sigma: shape {data_obj.sigma.shape}")  # type: ignore[attr-defined]
        else:
            data_obj.sigma_is_default = False  # type: ignore[attr-defined]
        _ensure_positive_sigma(data_obj)

        # Extract 1D time vectors from 2D meshgrids if needed
        if hasattr(data_obj, "t1"):
            t1 = np.asarray(data_obj.t1)
            if t1.ndim == 2:
                data_obj.t1 = t1[:, 0]
                logger.debug(
                    f"Extracted 1D t1 vector from 2D meshgrid: {t1.shape} -> {data_obj.t1.shape}",
                )
            elif t1.ndim != 1:
                raise ValueError(f"t1 must be 1D or 2D array, got shape {t1.shape}")

        if hasattr(data_obj, "t2"):
            t2 = np.asarray(data_obj.t2)
            if t2.ndim == 2:
                data_obj.t2 = t2[0, :]
                logger.debug(
                    f"Extracted 1D t2 vector from 2D meshgrid: {t2.shape} -> {data_obj.t2.shape}",
                )
            elif t2.ndim != 1:
                raise ValueError(f"t2 must be 1D or 2D array, got shape {t2.shape}")

        # Gap L: the laminar_flow shear term reads it, so it must come from the configuration
        # (analyzer_parameters.geometry.stator_rotor_gap) and is never invented. Modes without a
        # shear term ignore it and receive the kernel's no-gap argument.
        # A data L is only checked against the configured gap, never used in its place.
        data_obj.L = _resolve_gap_for_local_fit(config, getattr(data_obj, "L", None))  # type: ignore[attr-defined]
        # dt comes from analyzer_parameters.dt only; a data dt is checked against it.
        data_obj.dt = _resolve_dt_for_local_fit(config, getattr(data_obj, "dt", None))  # type: ignore[attr-defined]
        logger.debug(f"Using time step dt = {data_obj.dt:.6f} s")  # type: ignore[attr-defined]

        return data_obj
    _ensure_positive_sigma(data)
    # An object input carries the same rule: dt and L are the configured ones. Work on a
    # shallow copy so the caller's object is not changed.
    data = copy.copy(data)
    data.L = _resolve_gap_for_local_fit(config, getattr(data, "L", None))
    data.dt = _resolve_dt_for_local_fit(config, getattr(data, "dt", None))
    return data


def _data_with_sigma_on_grid(data: dict[str, Any]) -> dict[str, Any]:
    """Return ``data`` with any ``sigma`` on the correlation stack's shape.

    Called before the per-start and CMA-ES ``except`` blocks, so a sigma that
    does not fit raises instead of becoming a failed result.
    """
    if "sigma" not in data:
        return data
    c2_shape = np.shape(data["c2_exp" if "c2_exp" in data else "g2"])
    return {**data, "sigma": sigma_on_data_grid(data["sigma"], c2_shape)}


def _validate_data(data: dict[str, Any]) -> None:
    """Validate experimental data structure (CLI or Direct format).

    CLI format uses ``wavevector_q_list``/``phi_angles_list``/``c2_exp``.
    Direct format uses ``q``/``phi``/``g2``. Both are accepted.
    """
    has_q = "wavevector_q_list" in data or "q" in data
    has_phi = "phi_angles_list" in data or "phi" in data
    has_c2 = "c2_exp" in data or "g2" in data
    missing: list[str] = []
    if not has_q:
        missing.append("wavevector_q_list or q")
    if not has_phi:
        missing.append("phi_angles_list or phi")
    if not has_c2:
        missing.append("c2_exp or g2")
    for key in ("t1", "t2"):
        if key not in data:
            missing.append(key)
    if missing:
        raise ValueError(f"Missing required data key(s): {missing}")

    # Accept either key: the missing-key check above allows "c2_exp" OR "g2",
    # so reading data["c2_exp"] directly would KeyError on g2-format callers.
    c2 = data.get("c2_exp", data.get("g2"))
    if c2 is not None:
        c2_arr = np.asarray(c2)
        # A scalar/0-d array has an empty ``.shape`` tuple, so ``.shape[0]``
        # raises IndexError instead of the ValueError this function's
        # contract promises for data-validation failures (empirically:
        # ``np.asarray(5.0).shape[0]`` raises). ``ndim == 0`` catches that
        # structurally-invalid case; ``size == 0`` catches any empty-array
        # shape — both are genuine "not real experimental data" failures.
        if c2_arr.ndim == 0 or c2_arr.size == 0:
            raise ValueError("Empty experimental data")
    require_single_time_axis(data)


def _get_analysis_mode(config: ConfigManager | dict[str, Any]) -> AnalysisMode:
    """Determine analysis mode from configuration.

    Returns the typed :class:`AnalysisMode` (a ``StrEnum``, so it compares equal
    to its string value everywhere downstream). ``ConfigManager`` validates the
    mode at construction, so the lookup value is always a recognised member.
    """
    return AnalysisMode(_config_mapping(config).get("analysis_mode", "static_isotropic"))


def _is_nlsq_diagnostics_enabled(config: ConfigManager | dict[str, Any]) -> bool:
    """Return True if ``optimization.nlsq.diagnostics.enabled`` is truthy."""
    config_dict: dict[str, Any] | None = None
    if hasattr(config, "config") and config.config:
        config_dict = config.config
    elif isinstance(config, dict):
        config_dict = config

    if not config_dict:
        return False

    nlsq_section = extract_nlsq_settings(config_dict)
    diagnostics = dict_section(nlsq_section, "diagnostics")
    return diagnostics_flag(diagnostics, False)


def _extract_shear_transform_config(
    config: ConfigManager | dict[str, Any],
) -> dict[str, Any]:
    config_dict: dict[str, Any] | None = None
    if hasattr(config, "config") and config.config:
        config_dict = config.config
    elif isinstance(config, dict):
        config_dict = config

    if not config_dict:
        return {}

    return extract_nlsq_settings(config_dict).get("shear_transforms", {})


def _load_initial_params_from_config(
    config: ConfigManager,
    analysis_mode: AnalysisMode,
    data: dict[str, Any] | None = None,
) -> tuple[dict[str, float] | None, dict[str, list[float]] | None]:
    """Load initial parameters from configuration file.

    Handles parameter name mapping between config format and code format.
    Missing physical parameters, contrast and offset get built-in values.

    Parameters
    ----------
    config : ConfigManager
        Configuration manager with initial_parameters section
    analysis_mode : str
        Analysis mode (static_isotropic or laminar_flow)
    data : dict, optional
        Experimental data used to estimate contrast/offset if not in config

    Returns
    -------
    dict or None
        Dictionary of initial parameters, or None if not found in config

    Raises
    ------
    ValueError
        If a value is not finite, or an unknown name leaves a physical
        parameter without a value.
    """
    if not hasattr(config, "config") or not config.config:
        return None, None

    config_dict = config.config
    init_params = config_dict.get("initial_parameters")
    if not init_params:
        return None, None

    if init_params.get("parameter_names") is None or "values" not in init_params:
        logger.warning(
            "Initial parameters in config missing 'parameter_names' or 'values'",
        )
        return None, None

    names = init_params["parameter_names"]
    values = init_params["values"]

    if values is None:  # the templates ship ``values: null``
        names, values = [], []

    if len(names) != len(values):
        logger.warning(
            f"Parameter name/value count mismatch: {len(names)} names, {len(values)} values",
        )
        return None, None

    # Build parameter dictionary with name mapping
    params = {}
    for name, value in zip(names, values, strict=False):
        mapped_name = PARAMETER_NAME_MAPPING.get(name, name)
        params[mapped_name] = coerce_finite_float(
            value, context=f"initial_parameters.values[{name}]"
        )

    # The fit needs every physical parameter, fitted or held, to have a start.
    defaults = _get_default_initial_params(analysis_mode)
    physical = _get_physical_param_names(analysis_mode)
    missing = {name: defaults[name] for name in physical if name not in params}
    unknown = [
        n for n in params if n not in physical and not str(n).startswith(("contrast", "offset"))
    ]
    if missing and unknown:
        raise ValueError(
            f"initial_parameters.parameter_names has unknown name(s) {unknown} while "
            f"{list(missing)} have no value. Check for a typo."
        )
    if missing:
        params.update(missing)
        logger.info("No initial value for %s; using the built-in ones", missing)

    # Add scaling parameters if missing
    # (config typically only includes physical parameters)
    # FIX (Nov 14, 2025): Use physically reasonable defaults instead of data estimation
    # PROBLEM: Data estimation from diagonal-corrected g2 gives wrong values
    #   - Estimated: contrast~0.055, offset~1.003 (from percentile + max)
    #   - Actual fitted: contrast~0.26, offset~0.77 (from previous successful runs)
    #   - Mismatch causes optimization to get stuck in wrong parameter space
    # SOLUTION: Use typical XPCS values as defaults
    # This start can itself collapse a fit onto a flat model (#165) or lose its diffusion
    # term (#166); NLSQWrapper then retries from other starts.
    if "contrast" not in params or "offset" not in params:
        # Use typical homodyne XPCS values (empirically validated)
        contrast_default = 0.3  # Typical range [0.1, 0.5] for homodyne detection
        offset_default = 0.8  # Typical range [0.5, 1.0] for baseline

        if "contrast" not in params:
            params["contrast"] = contrast_default
            logger.info(f"Using default contrast={contrast_default:.3f} (typical homodyne XPCS)")
        if "offset" not in params:
            params["offset"] = offset_default
            logger.info(f"Using default offset={offset_default:.3f} (typical homodyne XPCS)")

    scaling_unset = bool(init_params.get("_scaling_unset"))  # written by --initial-*
    if scaling_unset:
        # The same start as with no block; fit_nlsq_jax then estimates both from the data.
        params.update(contrast=defaults["contrast"], offset=defaults["offset"])

    # Validate parameter count matches analysis mode
    expected_count = 5 if "static" in analysis_mode.lower() else 9
    if len(params) != expected_count:
        logger.warning(
            f"Parameter count mismatch for {analysis_mode}: "
            f"got {len(params)}, expected {expected_count}",
        )
        # Don't return None - let validation/clipping handle it

    per_angle_scaling: dict[str, list[float]] | None = None
    # A block without names or values was never read, per-angle scaling included.
    per_angle_cfg = None if scaling_unset else init_params.get("per_angle_scaling")
    if isinstance(per_angle_cfg, dict):
        contrast_vals = per_angle_cfg.get("contrast")
        offset_vals = per_angle_cfg.get("offset")
        try:
            contrast_array = (
                [
                    coerce_finite_float(x, context="per_angle_scaling.contrast")
                    for x in contrast_vals
                ]
                if isinstance(contrast_vals, (list, tuple))
                else None
            )
            offset_array = (
                [coerce_finite_float(x, context="per_angle_scaling.offset") for x in offset_vals]
                if isinstance(offset_vals, (list, tuple))
                else None
            )
        except (TypeError, ValueError) as e:
            logger.warning(
                f"per_angle_scaling in initial_parameters has non-numeric contrast/offset "
                f"entries; ignoring overrides: {e}",
            )
            contrast_array = offset_array = None

        if contrast_array and offset_array and len(contrast_array) == len(offset_array):
            per_angle_scaling = {
                "contrast": contrast_array,
                "offset": offset_array,
            }
        elif contrast_array or offset_array:
            logger.warning(
                "per_angle_scaling in initial_parameters must provide equal-length contrast/offset arrays; ignoring overrides",
            )

    logger.debug(f"Loaded {len(params)} parameters from config: {list(params.keys())}")
    return params, per_angle_scaling


def _estimate_contrast_offset_from_data(
    data: Any,
) -> tuple[float, float]:
    """Estimate contrast and offset from experimental g2 data.

    For XPCS correlation function: c₂(φ,t₁,t₂) = offset + contrast × [c₁(φ,t₁,t₂)]²

    Parameters
    ----------
    data : dict or object
        Experimental data with 'g2' or 'c2_exp' key/attribute containing correlation data

    Returns
    -------
    contrast : float
        Estimated contrast parameter (amplitude of correlations)
    offset : float
        Estimated offset parameter (baseline of g2)
    """
    # Extract g2 data (try multiple possible key names)
    # Note: Cannot use `or` operator with numpy arrays as it evaluates truth value
    # Support both dict-like and object-like data access
    if isinstance(data, dict):
        g2 = data.get("g2")
        if g2 is None:
            g2 = data.get("c2_exp")
    else:
        g2 = getattr(data, "g2", None)
        if g2 is None:
            g2 = getattr(data, "c2_exp", None)

    if g2 is None:
        logger.warning(
            "Could not estimate contrast/offset: no 'g2' or 'c2_exp' in data. "
            "Using generic defaults (0.5, 1.0)"
        )
        return 0.5, 1.0

    # Convert to numpy array if needed
    g2_array = np.asarray(g2)

    # Estimate offset from baseline (5th percentile to avoid outliers)
    offset_est = float(np.nanpercentile(g2_array, 5))

    # Estimate contrast from amplitude (max - baseline)
    # For c2 = offset + contrast * [c1]^2, max occurs at c1^2=1
    max_g2 = float(np.nanmax(g2_array))
    contrast_est = max_g2 - offset_est

    # Sanity checks (NaN/Inf must be caught explicitly: IEEE-754 relational
    # comparisons against NaN are always False, so `nan <= 0` never triggers)
    if (
        not (np.isfinite(contrast_est) and np.isfinite(offset_est))
        or contrast_est <= 0
        or offset_est <= 0
    ):
        logger.warning(
            f"Invalid estimated contrast={contrast_est:.3f} or offset={offset_est:.3f}. "
            f"Using generic defaults (0.5, 1.0)"
        )
        return 0.5, 1.0

    logger.info(
        f"Estimated scaling parameters from data: "
        f"contrast={contrast_est:.4f}, offset={offset_est:.4f} "
        f"(g2 range: [{np.nanmin(g2_array):.4f}, {np.nanmax(g2_array):.4f}])"
    )

    return contrast_est, offset_est


def _get_default_initial_params(analysis_mode: AnalysisMode) -> dict[str, float]:
    """Get default initial parameters for analysis mode.

    NOTE: This function provides generic physical parameter defaults.
    Contrast and offset should be estimated from experimental data
    using _estimate_contrast_offset_from_data() before calling this function.
    """
    # Static isotropic mode (3 parameters)
    if "static" in analysis_mode.lower():
        return {
            "contrast": 0.5,  # Generic default - should be replaced with data estimate
            "offset": 1.0,  # Generic default - should be replaced with data estimate
            "D0": 10000.0,
            "alpha": -1.5,
            "D_offset": 0.0,
        }
    # Laminar flow mode (7 parameters)
    return {
        "contrast": 0.5,  # Generic default - should be replaced with data estimate
        "offset": 1.0,  # Generic default - should be replaced with data estimate
        "D0": 10000.0,
        "alpha": -1.5,
        "D_offset": 0.0,
        "gamma_dot_t0": 0.001,
        "beta": 0.0,
        "gamma_dot_t_offset": 0.0,
        "phi0": 0.0,
    }


def _get_parameter_bounds(
    analysis_mode: AnalysisMode,
    param_space: ParameterSpace,
) -> dict[str, tuple[float, float]]:
    """Get parameter bounds for analysis mode."""
    bounds = {
        "contrast": param_space.contrast_bounds,
        "offset": param_space.offset_bounds,
        "D0": param_space.D0_bounds,
        "alpha": param_space.alpha_bounds,
        "D_offset": param_space.D_offset_bounds,
    }

    if "laminar" in analysis_mode.lower():
        bounds.update(
            {
                "gamma_dot_t0": param_space.gamma_dot_t0_bounds,
                "beta": param_space.beta_bounds,
                "gamma_dot_t_offset": param_space.gamma_dot_t_offset_bounds,
                "phi0": param_space.phi0_bounds,
            },
        )

    return bounds


def _get_param_names(analysis_mode: AnalysisMode) -> list[str]:
    """Get parameter names for a given analysis mode.

    Parameters
    ----------
    analysis_mode : str
        Analysis mode (e.g., 'static_anisotropic', 'static_isotropic', 'laminar_flow')

    Returns
    -------
    list[str]
        List of parameter names in the order they appear in the parameter array
    """
    if "static" in analysis_mode.lower():
        return ["contrast", "offset", "D0", "alpha", "D_offset"]
    return [
        "contrast",
        "offset",
        "D0",
        "alpha",
        "D_offset",
        "gamma_dot_t0",
        "beta",
        "gamma_dot_t_offset",
        "phi0",
    ]


def _get_physical_param_names(analysis_mode: AnalysisMode) -> list[str]:
    """Get physical parameter names for a given analysis mode.

    Unlike _get_param_names, this excludes scaling parameters (contrast, offset)
    and returns only the physical parameters.

    Parameters
    ----------
    analysis_mode : str
        Analysis mode (e.g., 'static_anisotropic', 'static_isotropic', 'laminar_flow')

    Returns
    -------
    list[str]
        List of physical parameter names
    """
    from xpcsjax.optimization.nlsq.nlsq_settings import (
        get_physical_param_names,
    )

    return get_physical_param_names(analysis_mode)


def _params_to_array(params: dict[str, float], analysis_mode: AnalysisMode) -> jnp.ndarray:
    """Convert parameter dictionary to array."""
    if "static" in analysis_mode.lower():
        return jnp.array(
            [
                params["contrast"],
                params["offset"],
                params["D0"],
                params["alpha"],
                params["D_offset"],
            ],
        )
    return jnp.array(
        [
            params["contrast"],
            params["offset"],
            params["D0"],
            params["alpha"],
            params["D_offset"],
            params["gamma_dot_t0"],
            params["beta"],
            params["gamma_dot_t_offset"],
            params["phi0"],
        ],
    )


def _bounds_to_arrays(
    bounds: dict[str, tuple[float, float]],
    analysis_mode: AnalysisMode,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Convert bounds dictionary to lower/upper bound arrays."""
    if "static" in analysis_mode.lower():
        param_order = ["contrast", "offset", "D0", "alpha", "D_offset"]
    else:
        param_order = [
            "contrast",
            "offset",
            "D0",
            "alpha",
            "D_offset",
            "gamma_dot_t0",
            "beta",
            "gamma_dot_t_offset",
            "phi0",
        ]

    lower = jnp.array([bounds[key][0] for key in param_order])
    upper = jnp.array([bounds[key][1] for key in param_order])

    return lower, upper


# =============================================================================
# Multi-Start Optimization Entry Point
# =============================================================================


class _SingleFitWorker:
    """Picklable worker class for parallel multi-start optimization.

    This class encapsulates the state needed for single NLSQ fits,
    making it suitable for use with ProcessPoolExecutor. The key is
    storing only picklable data (dict, str, bool) rather than complex
    objects like ConfigManager.

    The ConfigManager is reconstructed in the worker process using
    config_override, which avoids pickle issues with loggers, file
    handles, and cached objects.

    Attributes
    ----------
    config_dict : dict
        Raw configuration dictionary (picklable).
    config_file : str
        Path to the original config file.
    per_angle_scaling : bool
        Whether to use per-angle contrast/offset scaling.
    analysis_mode : str
        Analysis mode ("laminar_flow", "static_anisotropic", or "static_isotropic").
    phys_free_mask : np.ndarray | None
        Boolean mask (length = n_physical) marking which physical parameters
        are free. When set, ``start_params`` is the NARROWED (free-subset)
        vector `fit_nlsq_multistart` samples via LHS -- see ``__call__``.
    fixed_physical_full : np.ndarray | None
        Full-length physical parameter values with the CONFIGURED fixed
        value already substituted at every fixed position (only meaningful
        together with ``phys_free_mask``).
    """

    def __init__(
        self,
        config: Any,  # ConfigManager
        per_angle_scaling: bool,
        analysis_mode: AnalysisMode,
        phys_free_mask: np.ndarray | None = None,
        fixed_physical_full: np.ndarray | None = None,
    ) -> None:
        # Extract picklable data from ConfigManager
        # This avoids pickle issues with loggers, file handles, etc.
        self.config_dict = config.config.copy()  # Raw dict is picklable
        self.config_file = config.config_file  # str is picklable
        self.per_angle_scaling = per_angle_scaling
        self.analysis_mode = analysis_mode
        self.phys_free_mask = phys_free_mask
        self.fixed_physical_full = fixed_physical_full

    def __call__(self, fit_data: dict[str, Any], start_params: np.ndarray) -> SingleStartResult:
        """Run a single NLSQ fit.

        Parameters
        ----------
        fit_data : dict
            XPCS data dictionary.
        start_params : np.ndarray
            Starting parameter values as array. NARROWED to the free
            physical subset when ``self.phys_free_mask`` is set -- restored
            to full length before use (see below).

        Returns
        -------
        SingleStartResult
            Result from this optimization run.
        """
        import time

        start_time = time.perf_counter()

        # Reconstruct ConfigManager in the worker process
        # Using config_override avoids file I/O and is faster
        from xpcsjax.config.manager import ConfigManager

        config = ConfigManager(
            config_file=self.config_file,
            config_override=self.config_dict,
        )

        param_names = _get_param_names(self.analysis_mode)

        # HONOR fixed_parameters/active_parameters: `fit_nlsq_multistart`
        # narrows the sampled vector to the free physical subset (avoids
        # wasting LHS budget on locked dimensions). Restore the fixed
        # physical positions here so `params_dict` (and every SingleStartResult
        # field below) is always full-length -- a Task-5/6-class bug would be
        # returning a narrow `final_params`/`initial_params` on the failure
        # path that downstream code (e.g. `to_optimization_result`) expects
        # to be full-length.
        if self.phys_free_mask is not None:
            from xpcsjax.optimization.nlsq.parameter_utils import restore_by_mask_numpy

            n_prefix = len(start_params) - int(self.phys_free_mask.sum())
            physical_full = restore_by_mask_numpy(
                start_params[n_prefix:], self.fixed_physical_full, self.phys_free_mask
            )
            full_start_params = np.concatenate([start_params[:n_prefix], physical_full])
        else:
            full_start_params = start_params

        # Convert array to dict
        params_dict = {name: float(full_start_params[i]) for i, name in enumerate(param_names)}

        try:
            result = fit_nlsq_jax(
                data=fit_data,
                config=config,
                initial_params=params_dict,
                per_angle_scaling=self.per_angle_scaling,
                _skip_global_selection=True,  # Prevent recursion from multistart
                _rank_cost=True,
            )
            # The private data-only cost (None under ``linear`` or on a route without a data
            # residual: such a start is then unscored, never ranked by chi-squared) and the
            # combined-fit markers travel to the shared ranker.
            data_cost = take_cost(result)
            markers = approximation_markers(result)  # the chunked notice is a recovery note

            return SingleStartResult(
                start_idx=0,
                initial_params=full_start_params,
                final_params=np.array(result.parameters),
                chi_squared=result.chi_squared,
                reduced_chi_squared=result.reduced_chi_squared,
                success=result.success,
                status=0,
                message=result.message,
                n_iterations=result.iterations,
                n_fev=result.iterations,
                wall_time=time.perf_counter() - start_time,
                covariance=result.covariance if hasattr(result, "covariance") else None,
                recovery_actions=list(result.recovery_actions),
                data_cost=data_cost,
                approximation_markers=markers,
                explains_data=(result.nlsq_diagnostics or {}).get("explains_data", True),
                diffusion_term_lost="diffusion_term_lost" in (result.nlsq_diagnostics or {}),
                structured_misfit="structured_misfit" in (result.nlsq_diagnostics or {}),
            )
        except (InstrumentSettingsError, AntiDegeneracyConfigError):
            raise  # a configuration error, not a failed start
        except (ValueError, RuntimeError, TypeError, OSError, MemoryError) as e:
            return SingleStartResult(
                start_idx=0,
                initial_params=full_start_params,
                final_params=full_start_params,
                chi_squared=np.inf,
                success=False,
                message=str(e),
                wall_time=time.perf_counter() - start_time,
            )


@log_performance(threshold=1.0)
def fit_nlsq_multistart(
    data: dict[str, Any],
    config: ConfigManager,
    initial_params: dict[str, float] | None = None,
    per_angle_scaling: bool = True,
) -> MultiStartResult:
    """Multi-start NLSQ optimization with Latin Hypercube Sampling.

    This function explores the parameter space using Latin Hypercube Sampling
    to avoid local minima. FULL strategy is always used regardless of dataset
    size - numerical precision and reproducibility take priority over speed.

    NOTE: Subsampling is explicitly NOT supported per project requirements.

    Parameters
    ----------
    data : dict[str, Any]
        XPCS experimental data with keys:
        - wavevector_q_list: Q-vector values
        - phi_angles_list: Azimuthal angles
        - t1, t2: Time coordinates
        - c2_exp: Experimental g2 correlation data
        - sigma (optional): Error weights
    config : ConfigManager
        Configuration manager with optimization.nlsq.multi_start settings.
    initial_params : dict[str, float], optional
        Initial parameter guess. If provided, included as one of the starts.
    per_angle_scaling : bool
        Whether to use per-angle contrast/offset scaling. Default: True.

    Returns
    -------
    MultiStartResult
        Aggregated results including:
        - best: Best result by chi-squared
        - all_results: All optimization attempts
        - strategy_used: "full" (only supported strategy)
        - n_unique_basins: Number of distinct local minima found
        - degeneracy_detected: Whether parameter degeneracy was detected

    Raises
    ------
    ImportError
        If multi-start module is not available.
    ValueError
        If multi-start is not enabled in configuration.

    Examples
    --------
    >>> config = ConfigManager("config.yaml")
    >>> # Ensure multi_start.enable: true in config
    >>> result = fit_nlsq_multistart(data, config)
    >>> print(f"Best chi2: {result.best.chi_squared:.4g}")
    >>> print(f"Strategy used: {result.strategy_used}")
    >>> if result.degeneracy_detected:
    ...     print(f"Warning: {result.n_unique_basins} distinct basins found")
    """
    if not HAS_MULTISTART:
        raise ImportError(
            "Multi-start optimization requires xpcsjax.optimization.nlsq.multistart. "
            "Ensure the multistart module is properly installed."
        )

    if not HAS_NLSQ_WRAPPER:
        raise ImportError("NLSQWrapper is required for multi-start optimization")

    # Extract multi-start config
    nlsq_dict = extract_nlsq_settings(config.config)
    multi_start_dict = dict_section(nlsq_dict, "multi_start")

    if not multi_start_dict.get("enable", False):
        raise ValueError(
            "Multi-start optimization is not enabled. "
            "Set optimization.nlsq.multi_start.enable: true in config."
        )
    _check_regularization_mode(config)

    from xpcsjax.optimization.nlsq.config import NLSQConfig

    nlsq_config = NLSQConfig.from_dict(nlsq_dict)
    ms_config = MultiStartConfig.from_nlsq_config(nlsq_config)

    # Validate data
    _validate_data(data)
    data = _data_with_sigma_on_grid(data)

    # Get analysis mode and parameter setup
    analysis_mode = _get_analysis_mode(config)
    param_space = ParameterSpace() if HAS_CORE_MODULES else None
    if ms_config.sampling_strategy == MIXED_LATIN_HYPERCUBE and "static" in analysis_mode.lower():
        raise ValueError(
            f"multi_start.sampling_strategy {MIXED_LATIN_HYPERCUBE!r} is only available for "
            f"laminar_flow, not for {analysis_mode}; use 'latin_hypercube' or 'random'."
        )

    # Load initial_params from config if not provided as argument
    # CRITICAL: User's initial parameters must be included in multi-start to ensure
    # the known-good solution is explored, especially for laminar_flow mode where
    # LHS starting points may not converge to the correct physical parameters
    if initial_params is None:
        initial_params, _ = _load_initial_params_from_config(config, analysis_mode, data)
        if initial_params is not None:
            logger.info("Loaded initial parameters from configuration for multi-start optimization")

    # Get bounds
    if HAS_PARAMETER_MANAGER:
        param_manager = ParameterManager(config.config, analysis_mode=analysis_mode)
        # Request the FULL parameter list explicitly: get_parameter_bounds()
        # with no args defaults to get_all_parameter_names(), which is
        # active_parameters-filtered and silently omits any excluded
        # physical parameter -- crashing _bounds_to_arrays below with a
        # KeyError for that name. Mirrors fit_nlsq_jax's own bounds-building
        # (this module, ~line 449), which always passes the mode's full
        # param_names explicitly for the same reason.
        bounds_list = param_manager.get_parameter_bounds(_get_param_names(analysis_mode))
        bounds_dict = {b["name"]: (b["min"], b["max"]) for b in bounds_list}
    else:
        bounds_dict = _get_parameter_bounds(analysis_mode, param_space)

    lower_bounds, upper_bounds = _bounds_to_arrays(bounds_dict, analysis_mode)
    bounds_array = np.column_stack([lower_bounds, upper_bounds])

    # HONOR fixed_parameters/active_parameters: narrow bounds_array (and,
    # further below, any custom start vector) to the free physical subset
    # BEFORE LHS generation/screening -- mirrors fit_nlsq_cmaes's strip
    # pattern in this module. Physics is always the tail of the full
    # parameter vector. `_SingleFitWorker` narrows/restores its own end
    # (see its __call__) using the mask and fixed values threaded below.
    physical_names = _get_physical_param_names(analysis_mode)
    n_physical = len(physical_names)
    phys_free_mask = None
    resolved_physical = None
    if HAS_PARAMETER_MANAGER:
        from xpcsjax.optimization.nlsq.parameter_utils import (
            resolve_optimized_physical_parameters,
        )

        # values_full must be the ACTUAL initial/configured physical values,
        # not the lower bound -- resolve_optimized_physical_parameters only
        # overwrites values_full at fixed_parameters-listed and equal-bound
        # positions (see its docstring); a position that is only
        # active_parameters-excluded is left exactly as passed in
        # here, and _SingleFitWorker later restores that slot from it. Using
        # lower_bounds silently moved an excluded parameter to its lower
        # bound instead of leaving it at its initial value. `initial_params`
        # here is a name-keyed dict (see the custom_starts block below, which already
        # assumes every physical_names entry is present); fall back to the
        # bounds midpoint when no initial values were provided at all,
        # mirroring _run_sequential_optimization's identical strategy.
        if initial_params is not None:
            physical_values_full = np.array(
                [initial_params[name] for name in physical_names], dtype=np.float64
            )
        else:
            physical_values_full = (lower_bounds[-n_physical:] + upper_bounds[-n_physical:]) / 2.0

        resolved_physical = resolve_optimized_physical_parameters(
            param_manager,
            physical_names,
            values_full=physical_values_full,
            lower_full=lower_bounds[-n_physical:],
            upper_full=upper_bounds[-n_physical:],
            # Equal contrast/offset bounds are held by every single start's fit.
            scaling_lower=bounds_array[:2, 0],
            scaling_upper=bounds_array[:2, 1],
        )
        if not resolved_physical.free_mask.all():
            phys_free_mask = resolved_physical.free_mask
            bounds_array = np.concatenate(
                [
                    bounds_array[:-n_physical],
                    bounds_array[-n_physical:][phys_free_mask],
                ]
            )
            lower_bounds = bounds_array[:, 0]
            upper_bounds = bounds_array[:, 1]

    # Create picklable single fit worker (replaces closure-based function)
    # This enables parallel execution with ProcessPoolExecutor
    single_fit_func = _SingleFitWorker(
        config=config,
        per_angle_scaling=per_angle_scaling,
        analysis_mode=analysis_mode,
        phys_free_mask=phys_free_mask,
        fixed_physical_full=resolved_physical.values_full
        if resolved_physical is not None
        else None,
    )

    # Create cost function for screening
    def cost_func(params: np.ndarray) -> float:
        """Quick cost evaluation for screening.

        Uses a heuristic based on distance from bounds center rather than
        full residual evaluation for efficiency during screening phase.
        """
        try:
            # FROZEN dimensions (lower == upper) are pinned to `lower` by
            # `generate_lhs_starts`, so testing them against the bounds made EVERY
            # start cost 1e20 and reduced screening to "keep the first n_keep in
            # generation order"; their zero `scale` also divides by zero below.
            # Score on the free dimensions only.
            free = np.asarray(upper_bounds) > np.asarray(lower_bounds)
            if not np.any(free):
                return 0.0
            p = np.asarray(params)[free]
            low = np.asarray(lower_bounds)[free]
            high = np.asarray(upper_bounds)[free]

            # Check if params are at bounds (return large cost)
            if np.any((p <= low) | (p >= high)):
                return 1e20

            # Approximate cost from parameter distance to center
            center = (low + high) / 2
            scale = high - low
            return float(np.sum(((p - center) / scale) ** 2))
        except (ValueError, IndexError, TypeError, FloatingPointError):
            return 1e20

    # Prepare custom_starts with user's initial parameters (if provided)
    custom_starts = None
    param_names = _get_param_names(analysis_mode)
    free_names = param_names
    if phys_free_mask is not None:
        free_names = param_names[:-n_physical] + [
            name for name, free in zip(physical_names, phys_free_mask, strict=True) if free
        ]
    if initial_params is not None:
        # Convert initial_params dict to array in correct order
        initial_array = np.array([initial_params[name] for name in param_names])
        if phys_free_mask is not None:
            # Narrow to the free physical subset, matching bounds_array above.
            initial_array = np.concatenate(
                [
                    initial_array[:-n_physical],
                    initial_array[-n_physical:][phys_free_mask],
                ]
            )
        custom_starts = [initial_array.tolist()]
        logger.info("Including user-specified initial parameters as custom start point")

    # Run multi-start optimization
    logger.info(
        f"Starting multi-start NLSQ with {ms_config.n_starts} starts, "
        f"strategy will be auto-selected based on dataset size"
    )

    result = run_multistart_nlsq(
        data=data,
        bounds=bounds_array,
        config=ms_config,
        single_fit_func=single_fit_func,
        cost_func=cost_func if ms_config.use_screening else None,
        custom_starts=custom_starts,
        param_names=free_names,
    )

    logger.info(
        f"Multi-start complete: strategy={result.strategy_used}, "
        f"best chi2={result.best.chi_squared:.4g}, "
        f"basins={result.n_unique_basins}"
    )

    result.resolved_physical = resolved_physical
    return result


def _cmaes_live_vector(
    x0: np.ndarray, full_values: np.ndarray | None, free_mask: np.ndarray | None
) -> np.ndarray:
    """Return the vector a failed CMA-ES run reports: the live ``x0``, held slots put back."""
    if free_mask is None or full_values is None:
        return x0
    from xpcsjax.optimization.nlsq.parameter_utils import restore_by_mask_numpy

    return restore_by_mask_numpy(x0, full_values, free_mask)


def _cmaes_failed_result(
    x0: np.ndarray,
    execution_time: float,
    e: Exception,
    held_physical: Any = None,
    stripped: bool = False,
) -> OptimizationResult:
    """Build the standard failed CMA-ES result."""
    from xpcsjax.optimization.nlsq.parameter_utils import failed_fit_vector

    parameters, uncertainties = failed_fit_vector(x0, held_physical, stripped=stripped)
    n_params = parameters.size
    return OptimizationResult(
        parameters=parameters,
        # No solve happened: free uncertainties unknown and flagged, held ones zero.
        uncertainties=uncertainties,
        covariance=np.full((n_params, n_params), np.nan),
        chi_squared=float("inf"),
        reduced_chi_squared=float("inf"),
        convergence_status="failed",
        iterations=0,
        execution_time=execution_time,
        device_info={
            "device": "cpu",
            "method": "cmaes",
            "adapter": "CMAESWrapper",
            "error": str(e),
        },
        recovery_actions=[],
        quality_flag="poor",
        nlsq_diagnostics={"covariance_is_placeholder": True},
    )


def _broadcast_scaling_mode_label(use_averaged_scaling: bool) -> str:
    """Resolve the one-word label for the constant/averaged broadcast paths.

    ``AntiDegeneracyController.use_constant`` is an umbrella over true
    fixed-constant scaling and the averaged broadcast (the ``auto`` default at
    ``n_phi >= constant_scaling_threshold``). Every log line that names the
    broadcast mode — the summary line and the parameter-expansion line — must
    derive its word from here and never hard-code "constant", so an averaged run
    never reports the contradictory "constant"/"fixed" wording. Centralizing the
    label keeps the tripwire in ``test_laminar_mode_banners.py`` honest.
    """
    return "averaged" if use_averaged_scaling else "constant"


def _anti_degeneracy_mode_summary(
    *, use_averaged_scaling: bool, n_optimized: int, n_total: int
) -> str:
    """Single source of truth for the constant/averaged broadcast summary line.

    An averaged run optimizes its 1 contrast + 1 offset and is neither
    ``constant`` nor ``fixed``; see :func:`_broadcast_scaling_mode_label`.
    """
    mode = _broadcast_scaling_mode_label(use_averaged_scaling)
    qualifier = "optimized broadcast scaling" if use_averaged_scaling else "fixed per-angle scaling"
    return (
        f"Anti-degeneracy: {mode} mode with {qualifier} "
        f"({n_optimized} optimized -> {n_total} total params)"
    )


@log_performance(threshold=1.0)
def fit_nlsq_cmaes(
    data: dict[str, Any],
    config: ConfigManager,
    initial_params: dict[str, float] | None = None,
    per_angle_scaling: bool = True,
) -> OptimizationResult:
    """CMA-ES global optimization for multi-scale parameter problems.

    Uses NLSQ's CMAESOptimizer with evosax backend for global optimization.
    Particularly beneficial for laminar_flow mode where parameters have
    vastly different scales (e.g., D₀ ~ 1e4 vs γ̇₀ ~ 1e-3, scale ratio > 1e7).

    Features:
    - Covariance Matrix Adaptation for multi-scale parameters
    - BIPOP restart strategy for robust convergence
    - Memory batching/streaming for large datasets
    - Optional L-M refinement of CMA-ES solution

    Parameters
    ----------
    data : dict[str, Any]
        XPCS experimental data (same format as fit_nlsq_jax).
    config : ConfigManager
        Configuration manager with optimization.nlsq.cmaes settings.
    initial_params : dict[str, float], optional
        Initial parameter guess. Used as CMA-ES starting point.
    per_angle_scaling : bool
        Whether to use per-angle contrast/offset scaling. Default: True.

    Returns
    -------
    OptimizationResult
        Optimization result with parameters, uncertainties, and diagnostics.

    Raises
    ------
    ImportError
        If CMA-ES is not available (requires NLSQ with evosax).
    ValueError
        If CMA-ES is not enabled in configuration, or if ``config``'s
        ``initial_parameters.fixed_parameters`` / ``active_parameters``
        names an unrecognized or scaling parameter, or leaves zero free
        physical parameters (see
        :func:`~xpcsjax.optimization.nlsq.parameter_utils.resolve_optimized_physical_parameters`).

    Examples
    --------
    >>> config = ConfigManager("config.yaml")
    >>> # Ensure cmaes.enable: true in config
    >>> result = fit_nlsq_cmaes(data, config)
    >>> print(f"Chi2: {result.chi_squared:.4e}")
    >>> print(f"Method: {result.device_info['method']}")
    """
    import time

    if not HAS_CMAES:
        raise ImportError(
            "CMA-ES requires NLSQ with evosax backend. Install with: pip install nlsq[evosax]"
        )

    # Extract CMA-ES config
    nlsq_dict = extract_nlsq_settings(config.config)
    cmaes_dict = dict_section(nlsq_dict, "cmaes")

    if not cmaes_dict.get("enable", False):
        raise ValueError(
            "CMA-ES optimization is not enabled. "
            "Set optimization.nlsq.cmaes.enable: true in config."
        )
    _check_regularization_mode(config)

    from xpcsjax.optimization.nlsq.config import NLSQConfig

    nlsq_config = NLSQConfig.from_dict(nlsq_dict)

    # Validate data
    _validate_data(data)
    data = _data_with_sigma_on_grid(data)

    # Get analysis mode and parameter setup
    analysis_mode = _get_analysis_mode(config)
    param_space = ParameterSpace() if HAS_CORE_MODULES else None

    logger.info("=" * 60)
    logger.info("CMA-ES GLOBAL OPTIMIZATION")
    logger.info("=" * 60)
    logger.info(f"Analysis mode: {analysis_mode}")
    logger.info(f"Preset: {nlsq_config.cmaes_preset}")

    # Set up initial parameters
    if initial_params is None:
        initial_params, _ = _load_initial_params_from_config(config, analysis_mode, data)
        if initial_params is None:
            initial_params = _get_default_initial_params(analysis_mode)
            logger.info("Using default initial parameters")
        else:
            logger.info("Using initial parameters from configuration")

    # Convert initial params to array
    x0 = _params_to_array(initial_params, analysis_mode)

    # Get bounds
    if HAS_PARAMETER_MANAGER:
        param_manager = ParameterManager(config.config, analysis_mode=analysis_mode)
        # Request the FULL parameter list explicitly: get_parameter_bounds()
        # with no args defaults to get_all_parameter_names(), which is
        # active_parameters-filtered and silently omits any excluded
        # physical parameter -- crashing _bounds_to_arrays below with a
        # KeyError for that name. Mirrors fit_nlsq_jax's own bounds-building
        # (this module, ~line 449), which always passes the mode's full
        # param_names explicitly for the same reason.
        bounds_list = param_manager.get_parameter_bounds(_get_param_names(analysis_mode))
        bounds_dict = {b["name"]: (b["min"], b["max"]) for b in bounds_list}
    else:
        bounds_dict = _get_parameter_bounds(analysis_mode, param_space)

    lower_bounds, upper_bounds = _bounds_to_arrays(bounds_dict, analysis_mode)
    bounds = (lower_bounds, upper_bounds)

    # Create CMA-ES wrapper config
    cmaes_config = CMAESWrapperConfig.from_nlsq_config(nlsq_config)

    # Create CMA-ES wrapper and check if we should use it
    wrapper = CMAESWrapper(cmaes_config)

    if nlsq_config.cmaes_auto_select:
        if not wrapper.should_use_cmaes(bounds, nlsq_config.cmaes_scale_threshold):
            # Scale ratio too low for CMA-ES, check fallback options
            # Fall back to multi-start if enabled and available, otherwise local optimization
            multi_start_dict = dict_section(nlsq_dict, "multi_start")
            if multi_start_dict.get("enable", False) and HAS_MULTISTART:
                logger.info(
                    f"[CMA-ES] Scale ratio < {nlsq_config.cmaes_scale_threshold}, "
                    "falling back to multi-start optimization"
                )
                ms_result = fit_nlsq_multistart(
                    data=data,
                    config=config,
                    initial_params=initial_params,
                    per_angle_scaling=per_angle_scaling,
                )
                return ms_result.to_optimization_result()
            logger.info(
                f"[CMA-ES] Scale ratio < {nlsq_config.cmaes_scale_threshold}, "
                "falling back to local NLSQ optimization"
            )
            # Use _skip_global_selection=True to avoid infinite loop
            return fit_nlsq_jax(
                data=data,
                config=config,
                initial_params=initial_params,
                per_angle_scaling=per_angle_scaling,
                _skip_global_selection=True,
            )

    # Resolved up front too, so a fit that fails early still reports held values.
    _held_physical = None
    if HAS_PARAMETER_MANAGER:
        from xpcsjax.optimization.nlsq.parameter_utils import (
            resolve_optimized_physical_parameters,
        )

        _names = _get_physical_param_names(analysis_mode)
        _scaling_cfg = param_manager.get_parameter_bounds(["contrast", "offset"])
        _held_physical = resolve_optimized_physical_parameters(
            param_manager,
            _names,
            values_full=np.asarray(x0)[-len(_names) :],
            lower_full=np.asarray(lower_bounds)[-len(_names) :],
            upper_full=np.asarray(upper_bounds)[-len(_names) :],
            scaling_lower=np.array([b["min"] for b in _scaling_cfg]),
            scaling_upper=np.array([b["max"] for b in _scaling_cfg]),
        )
    _cmaes_free_mask = None  # over the whole optimizer vector, True where free
    _cmaes_full_values = None

    # Prepare data arrays for CMA-ES
    # Need to build model function and flatten data
    start_time = time.time()

    try:
        # Use adapter's model building infrastructure
        from xpcsjax.optimization.nlsq.adapter import get_or_create_model

        # Prepare phi angles
        phi_key = "phi_angles_list" if "phi_angles_list" in data else "phi"
        phi_angles = np.asarray(data[phi_key])
        n_phi = len(phi_angles)

        # Get q value
        if "wavevector_q_list" in data:
            q = float(np.asarray(data["wavevector_q_list"])[0])
            if not np.isfinite(q):
                raise ValueError(
                    "wavevector_q_list[0] is not finite (NaN/inf); a "
                    "bad-pixel q-value must not silently reach the fit"
                )
        else:
            q = float(data.get("q", 0.01))
            if not np.isfinite(q):
                raise ValueError(
                    "q is not finite (NaN/inf); a bad-pixel q-value must not silently reach the fit"
                )

        # dt is read from the configuration only (never derived from the time spacing).
        try:
            dt_val: float | None = _resolve_dt_for_local_fit(config, data.get("dt"))
        except InstrumentSettingsError:
            # The combined dt + gap error is raised once the gap has been checked, below.
            dt_val = None
        try:
            gap_val = _resolve_gap_for_local_fit(config, data.get("L"), analysis_mode)
        except InstrumentSettingsError:
            gap_val = NO_GAP_KERNEL_ARG  # the same combined error is raised below

        # Get model and function
        model, model_func, cache_hit = get_or_create_model(
            analysis_mode=analysis_mode,
            phi_angles=phi_angles,
            q=q,
            per_angle_scaling=per_angle_scaling,
            enable_jit=True,
            dt=dt_val,
            L=gap_val,
        )

        logger.debug(f"Model cache {'hit' if cache_hit else 'miss'}")

        # Prepare data arrays
        t1_key = "t1"
        t2_key = "t2"
        g2_key = "c2_exp" if "c2_exp" in data else "g2"

        t1 = np.asarray(data[t1_key])
        t2 = np.asarray(data[t2_key])
        g2 = np.asarray(data[g2_key])

        # Handle 2D meshgrids
        if t1.ndim == 2:
            t1 = t1[:, 0]
        if t2.ndim == 2:
            t2 = t2[0, :]

        # Get sigma (uncertainty)
        _sigma_is_default = "sigma" not in data
        if not _sigma_is_default:
            # This path never goes through `_normalize_data_to_object`, so apply
            # the same boundary guard here: sigma is a divisor of every residual,
            # and a zero/NaN entry silently yields an inf/NaN chi2.
            sigma = data["sigma"]
            if not np.all(np.isfinite(sigma)):
                raise ValueError("sigma values must be finite")
            if np.any(sigma <= 0):
                raise ValueError("sigma values must be strictly positive")
        else:
            sigma = _DEFAULT_SIGMA * np.ones_like(g2)

        # Flatten data for CMA-ES
        # Flatten g2 and sigma
        ydata = g2.flatten()
        sigma_flat = sigma.flatten()

        n_data = len(ydata)
        logger.info(f"Data points: {n_data:,}")

        # Number of physical parameters
        n_physical = len(_get_physical_param_names(analysis_mode))

        # ==========================================================================
        # ANTI-DEGENERACY INTEGRATION
        # ==========================================================================
        # For laminar_flow mode with per-angle scaling, the parameter space can be
        # degenerate: per-angle contrast/offset can absorb shear signals.
        #
        # Two modes:
        # - averaged: Compute N quantile estimates, AVERAGE to 1 contrast + 1 offset,
        #                  OPTIMIZE these 2 along with 7 physical = 9 params
        # - constant: Compute N quantile estimates, use per-angle values DIRECTLY
        #                   as FIXED scaling, OPTIMIZE only 7 physical params
        # ==========================================================================
        use_constant_mode = False
        use_fixed_scaling = False
        use_averaged_scaling = False
        ad_controller = None
        is_laminar_flow = analysis_mode == "laminar_flow"
        # L1-L4 (per-angle reparam / hierarchical / regularization / gradient
        # monitoring) apply to ALL homodyne modes with per-angle scaling; only L5
        # (shear weighting) stays gated to laminar_flow. The controller's
        # _LAYER_GATES suppresses L5 internally for non-laminar modes, and the L5
        # application block below is independently is_laminar_flow-gated, so
        # constructing the controller for static modes is safe.
        is_homodyne = analysis_mode in {
            "static_anisotropic",
            "static_isotropic",
            "laminar_flow",
        }
        fixed_contrast_per_angle = None
        fixed_offset_per_angle = None

        if HAS_ANTI_DEGENERACY and per_angle_scaling and is_homodyne:
            # Load anti-degeneracy config
            anti_degeneracy_config = nlsq_dict.get("anti_degeneracy", {})

            if anti_degeneracy_config:
                phi_unique_rad = np.deg2rad(phi_angles)
                ad_controller = AntiDegeneracyController.from_config(
                    config_dict=anti_degeneracy_config,
                    n_phi=n_phi,
                    phi_angles=phi_unique_rad,
                    n_physical=n_physical,
                    per_angle_scaling=per_angle_scaling,
                    is_laminar_flow=is_laminar_flow,
                    analysis_mode=analysis_mode,
                )

                if ad_controller.is_enabled:
                    from xpcsjax.optimization.nlsq.anti_degeneracy_logging import (
                        log_effective_mode_from_controller,
                    )

                    log_effective_mode_from_controller(logger, ad_controller)

                if ad_controller.is_enabled and ad_controller.use_constant:
                    use_constant_mode = True
                    # Distinguish between constant and averaged
                    use_fixed_scaling = ad_controller.use_fixed_scaling
                    use_averaged_scaling = ad_controller.use_averaged_scaling

                    if use_fixed_scaling:
                        logger.info("=" * 60)
                        logger.info("ANTI-DEGENERACY: Enabled for CMA-ES")
                        logger.info(
                            f"  Quantile estimation: N={n_phi} contrast + N={n_phi} offset values"
                        )
                        logger.info("  Per-angle values: FIXED (not optimized)")
                        logger.info("=" * 60)
                    else:
                        logger.info("=" * 60)
                        logger.info("ANTI-DEGENERACY: Enabled for CMA-ES")
                        logger.info(
                            f"  Quantile estimation: N={n_phi} contrast + N={n_phi} offset values"
                        )
                        logger.info("  Averaged to: 1 contrast + 1 offset (OPTIMIZED)")
                        logger.info("=" * 60)

        # Handle parameter expansion based on anti-degeneracy mode
        if per_angle_scaling and not use_constant_mode:
            # Standard behavior: expand to per-angle parameters (13 params for n_phi=3)
            if len(x0) == 2 + n_physical:
                from xpcsjax.optimization.nlsq.data_prep import (
                    expand_per_angle_parameters,
                )

                expanded = expand_per_angle_parameters(
                    x0,
                    bounds,
                    n_phi,
                    n_physical,
                    logger=logger,
                )
                x0 = expanded.params
                bounds = expanded.bounds
                lower_bounds, upper_bounds = bounds
            effective_per_angle_scaling = True
        elif use_constant_mode:
            # CONSTANT MODE: Compute per-angle scaling from quantiles
            # - use_fixed_scaling: per-angle values FIXED, optimize 7 physical only
            # - use_averaged_scaling: average to 2 values, optimize 9 params
            from xpcsjax.optimization.nlsq.parameter_utils import (
                compute_quantile_per_angle_scaling,
            )

            logger.info("=" * 60)
            logger.info("Computing per-angle scaling from quantiles")
            logger.info("=" * 60)

            # Create stratified data structure for quantile computation
            # Build flat arrays for all phi angles
            t1_mesh_temp, t2_mesh_temp = np.meshgrid(t1, t2, indexing="ij")
            n_time_points_temp = t1_mesh_temp.size

            # Build arrays with phi information
            g2_flat_all = []
            t1_flat_all = []
            t2_flat_all = []
            phi_flat_all = []

            for i_phi, phi_val in enumerate(phi_angles):
                # g2 shape is (n_phi, n_t1, n_t2)
                g2_slice = g2[i_phi].flatten()
                g2_flat_all.append(g2_slice)
                t1_flat_all.append(t1_mesh_temp.flatten())
                t2_flat_all.append(t2_mesh_temp.flatten())
                phi_flat_all.append(np.full(n_time_points_temp, phi_val))

            # Create simple data container for quantile estimation
            class SimpleStratifiedData:
                def __init__(self, g2_flat: Any, phi_flat: Any, t1_flat: Any, t2_flat: Any) -> None:
                    self.g2_flat = g2_flat
                    self.phi_flat = phi_flat
                    self.t1_flat = t1_flat
                    self.t2_flat = t2_flat

            stratified_for_quantile = SimpleStratifiedData(
                g2_flat=np.concatenate(g2_flat_all),
                phi_flat=np.concatenate(phi_flat_all),
                t1_flat=np.concatenate(t1_flat_all),
                t2_flat=np.concatenate(t2_flat_all),
            )

            # Get contrast/offset bounds from initial bounds
            contrast_bounds = (float(lower_bounds[0]), float(upper_bounds[0]))
            offset_bounds = (float(lower_bounds[1]), float(upper_bounds[1]))

            # Compute per-angle scaling from quantiles
            fixed_contrast_per_angle, fixed_offset_per_angle = compute_quantile_per_angle_scaling(
                stratified_data=stratified_for_quantile,
                contrast_bounds=contrast_bounds,
                offset_bounds=offset_bounds,
                logger=logger,
            )

            logger.info(
                f"Per-angle scaling computed:\n"
                f"  Contrast: mean={np.nanmean(fixed_contrast_per_angle):.4f}, "
                f"range=[{np.nanmin(fixed_contrast_per_angle):.4f}, {np.nanmax(fixed_contrast_per_angle):.4f}]\n"
                f"  Offset: mean={np.nanmean(fixed_offset_per_angle):.4f}, "
                f"range=[{np.nanmin(fixed_offset_per_angle):.4f}, {np.nanmax(fixed_offset_per_angle):.4f}]"
            )

            if use_fixed_scaling:
                # FIXED CONSTANT MODE: Use per-angle values DIRECTLY as FIXED
                # Optimize only 7 physical parameters
                logger.info("Fixed constant mode: per-angle scaling will be FIXED")

                # Extract physical parameters only from x0
                if len(x0) == 2 + n_physical:
                    # [contrast, offset, physical] format - extract physical only
                    physical_params = x0[2:]
                    x0 = physical_params.copy()
                    logger.info(f"Reduced to physical params only: {len(x0)} params")
                elif len(x0) == 2 * n_phi + n_physical:
                    # Per-angle format - extract physical only
                    physical_params = x0[2 * n_phi :]
                    x0 = physical_params.copy()
                    logger.info(f"Reduced per-angle to physical only: {len(x0)} params")
                elif len(x0) == n_physical:
                    # Already physical only
                    logger.info(f"Already physical params only: {len(x0)} params")

                # Update bounds for 7-parameter format: [*physical]
                if len(lower_bounds) == 2 + n_physical:
                    lower_bounds = lower_bounds[2:]
                    upper_bounds = upper_bounds[2:]
                elif len(lower_bounds) == 2 * n_phi + n_physical:
                    lower_bounds = lower_bounds[2 * n_phi :]
                    upper_bounds = upper_bounds[2 * n_phi :]

                bounds = (lower_bounds, upper_bounds)
                logger.info(
                    f"CMA-ES using fixed constant mode: {len(x0)} parameters (7 physical only)"
                )

            else:
                # AUTO AVERAGED MODE: Average to 2 values, optimize 9 params
                avg_contrast = float(np.nanmean(fixed_contrast_per_angle))
                avg_offset = float(np.nanmean(fixed_offset_per_angle))

                logger.info(
                    f"Auto averaged mode: scaling averaged to contrast={avg_contrast:.4f}, offset={avg_offset:.4f}"
                )

                # Build 9-parameter initial guess: [contrast_avg, offset_avg, *physical]
                if len(x0) == 2 + n_physical:
                    # Already in [contrast, offset, physical] format
                    physical_params = x0[2:]
                    x0 = np.concatenate([[avg_contrast], [avg_offset], physical_params])
                    logger.info(
                        f"Using averaged quantile estimates for scaling: contrast={avg_contrast:.4f}, offset={avg_offset:.4f}"
                    )
                elif len(x0) == 2 * n_phi + n_physical:
                    # Per-angle format: reduce to [contrast_avg, offset_avg, physical]
                    physical_params = x0[2 * n_phi :]
                    x0 = np.concatenate([[avg_contrast], [avg_offset], physical_params])
                    logger.info(f"Reduced per-angle to averaged: {len(x0)} params")
                elif len(x0) == n_physical:
                    # Physical only: prepend averaged scaling
                    x0 = np.concatenate([[avg_contrast], [avg_offset], x0])
                    logger.info(f"Prepended averaged scaling: {len(x0)} params")

                # Update bounds for 9-parameter format: [contrast, offset, *physical]
                if len(lower_bounds) == 2 + n_physical:
                    # Already correct format
                    pass
                elif len(lower_bounds) == 2 * n_phi + n_physical:
                    # Per-angle format: reduce to single scaling bounds
                    lower_bounds = np.concatenate(
                        [
                            [lower_bounds[0]],  # Single contrast bound
                            [lower_bounds[n_phi]],  # Single offset bound
                            lower_bounds[2 * n_phi :],  # Physical bounds
                        ]
                    )
                    upper_bounds = np.concatenate(
                        [
                            [upper_bounds[0]],
                            [upper_bounds[n_phi]],
                            upper_bounds[2 * n_phi :],
                        ]
                    )
                bounds = (lower_bounds, upper_bounds)
                logger.info(
                    f"CMA-ES using auto averaged mode: {len(x0)} parameters (9 = 7 physical + 2 averaged)"
                )

            effective_per_angle_scaling = False
        else:
            effective_per_angle_scaling = False

        # Create wrapped model function for CMA-ES
        # IMPORTANT: This function must be JAX-traceable for CMA-ES JIT compilation
        # Use JAX operations throughout to avoid TracerArrayConversionError
        t1_mesh, t2_mesh = np.meshgrid(t1, t2, indexing="ij")

        # Diagonal filtering for CMA-ES (configurable)
        # At t1==t2, the experimental g2 has a diagonal correction applied at load
        # time but the CMA-ES theory function does not apply this correction,
        # creating systematic residual mismatch. Two approaches:
        # - "remove" (default): Filter diagonal points from data (clean, ~0.1% data loss)
        # - "none": Keep all points (matches stratified LS point count, but residual
        #   mismatch at diagonal persists for theory values)
        diagonal_mode = cmaes_dict.get("diagonal_filtering", "remove")

        idx1, idx2 = np.meshgrid(np.arange(len(t1)), np.arange(len(t2)), indexing="ij")
        if diagonal_mode == "remove":
            non_diag_single = (idx1 != idx2).flatten()
            non_diag_all = np.tile(non_diag_single, n_phi)

            n_before_diag = len(ydata)
            ydata = ydata[non_diag_all]
            sigma_flat = sigma_flat[non_diag_all]
            n_data = len(ydata)
            n_diag_removed = n_before_diag - n_data
            logger.info(
                f"Diagonal filtering: removed {n_diag_removed:,} points "
                f"({100 * n_diag_removed / n_before_diag:.1f}%)"
            )
        else:
            non_diag_single = np.ones(idx1.size, dtype=bool)
            non_diag_all = np.ones(len(ydata), dtype=bool)
            logger.info(
                f"Diagonal filtering: disabled (mode={diagonal_mode!r}), "
                f"keeping all {len(ydata):,} points"
            )

        # Pre-compute data arrays as JAX arrays for efficiency (post diagonal filter)
        t1_flat_np = t1_mesh.flatten()[non_diag_single]
        t2_flat_np = t2_mesh.flatten()[non_diag_single]
        n_time_points = len(t1_flat_np)
        t1_flat = jnp.array(t1_flat_np)
        t2_flat = jnp.array(t2_flat_np)

        # Build phi indices: each time grid repeats for all phi angles
        # phi_indices[k] gives which phi angle point k belongs to
        phi_indices = jnp.repeat(jnp.arange(n_phi), n_time_points)

        # Build phi values for each point
        phi_values = jnp.array(phi_angles)[phi_indices]

        # Tile time arrays for all phi angles
        t1_all = jnp.tile(t1_flat, n_phi)
        t2_all = jnp.tile(t2_flat, n_phi)

        # Full unique-time grid (pre-tiling) for the element-wise g1 integral —
        # avoids the hardcoded 10001-point fallback grid silently truncating
        # datasets with more unique lag times (see model_for_cmaes below).
        t1_time_grid = jnp.asarray(t1)

        # dt (and, for laminar_flow only, the stator-rotor gap L) come from the configuration
        # only. There is no default for either: a missing value would be fitted with an
        # invented number and "converge". A data dt / L is checked against it, never used.
        _missing: list[str] = []
        _invalid: list[str] = []
        _structural: tuple[str, ...] = ()
        dt_val = 0.0
        try:
            dt_val = _resolve_dt_for_local_fit(config, data.get("dt"))
        except InstrumentSettingsError as dt_error:
            _missing.extend(dt_error.missing)
            _invalid.extend(dt_error.invalid)
        # The gap rules live in one place; static modes get the no-gap constant from it.
        L_val = NO_GAP_KERNEL_ARG
        try:
            L_val = _resolve_gap_for_local_fit(config, data.get("L"), analysis_mode)
        except InstrumentSettingsError as gap_error:
            _missing.extend(gap_error.missing)
            _invalid.extend(gap_error.invalid)
            _structural = gap_error.structural
        if _missing or _invalid:
            raise InstrumentSettingsError(tuple(_missing), tuple(_invalid), _structural)

        # Pre-compute physics factors (outside the traced function for efficiency)
        wavevector_q_squared_half_dt = 0.5 * (q**2) * dt_val
        sinc_prefactor = 0.5 / np.pi * q * L_val * dt_val

        # ======================================================================
        # SHEAR-SENSITIVITY WEIGHTING FOR CMA-ES (Fix #6)
        # ======================================================================
        # Apply angle-dependent weighting to sigma to emphasize shear-sensitive
        # angles (parallel/antiparallel to flow). Unlike stratified LS, CMA-ES
        # is derivative-free so gradient cancellation is not the concern.
        # Instead, weighting helps CMA-ES prioritize fit quality at angles
        # that are most informative for shear parameters.
        # ======================================================================
        _sigma_shear_weighted = False
        if (
            is_laminar_flow
            and ad_controller is not None
            and ad_controller.is_enabled
            and hasattr(ad_controller, "shear_weighter")
            and ad_controller.shear_weighter is not None
        ):
            # Get phi0 from current x0 (may be NLSQ warm-started)
            # phi0 is stored in degrees in the parameter array (same as config/bounds).
            # The physics block is ALWAYS the last n_physical entries regardless of the
            # scaling-head layout (0 for physics-only, 2 for averaged, 2*n_phi for the
            # individual/per-angle CMA-ES vector). Slicing a fixed 2-element head would
            # read the wrong index (e.g. D_offset instead of phi0) in individual mode.
            physical_params = np.where(  # equal bounds fix a value x0 may not hold yet
                bounds[0][-n_physical:] == bounds[1][-n_physical:],
                bounds[0][-n_physical:],
                x0[len(x0) - n_physical :],
            )
            phi0_idx = _get_physical_param_names(analysis_mode).index("phi0")
            # If phi0 is itself a fixed_parameters override, x0's warm-started
            # value may not equal the configured override yet (this runs
            # BEFORE resolve_optimized_physical_parameters/the fixed-value
            # restore further below) -- read the configured value directly
            # instead of trusting x0 (same class as hybrid_streaming.py's
            # initial_phi0 fix).
            _cmaes_fixed_phi0 = (
                param_manager.get_fixed_parameters().get("phi0") if HAS_PARAMETER_MANAGER else None
            )
            phi0_current_deg = (
                float(_cmaes_fixed_phi0)
                if _cmaes_fixed_phi0 is not None
                else float(physical_params[phi0_idx])
            )

            # Compute per-angle shear weights
            shear_weights = ad_controller.shear_weighter.get_weights(phi0_current_deg)
            shear_weights_np = np.asarray(shear_weights)

            # Broadcast per-angle weights to per-point weights
            # Each angle's weight applies to all its time points
            per_point_weights = np.repeat(shear_weights_np, n_time_points)

            # Apply weighting: divide sigma by sqrt(weight) so that
            # higher-weighted angles have smaller effective sigma
            # (larger contribution to chi-squared)
            sigma_flat = sigma_flat / np.sqrt(np.maximum(per_point_weights, 0.01))
            _sigma_shear_weighted = True

            logger.info(
                f"[CMA-ES] Shear weighting applied: phi0={phi0_current_deg:.1f} deg, "
                f"weight range=[{np.min(shear_weights_np):.3f}, {np.max(shear_weights_np):.3f}]"
            )

        # Import the core JAX computation function that supports element-wise mode
        from xpcsjax.core.jax_backend import _compute_g1_total_core

        # Note: In constant mode, we have two sub-modes:
        # - averaged: 9 parameters [contrast_avg, offset_avg, *physical]
        # - constant: 7 parameters [*physical] (scaling from pre-computed arrays)

        # Convert fixed per-angle scaling to JAX arrays if using fixed scaling
        fixed_contrast_jax = None
        fixed_offset_jax = None
        if use_fixed_scaling and fixed_contrast_per_angle is not None:
            # The quantile estimator returns scaling in SORTED-unique phi order, but
            # phi_indices index data rows: gather into row order (identity for
            # ascending phi). The result still reports the sorted-order arrays.
            from xpcsjax.optimization.nlsq.data_prep import rows_to_sorted_phi_index

            _row_to_sorted = rows_to_sorted_phi_index(phi_angles)
            fixed_contrast_jax = jnp.asarray(np.asarray(fixed_contrast_per_angle)[_row_to_sorted])
            fixed_offset_jax = jnp.asarray(np.asarray(fixed_offset_per_angle)[_row_to_sorted])

        # ==========================================================================
        # HONOR fixed_parameters/active_parameters: strip fixed physical
        # parameters from the optimizer vector ONCE, immediately before
        # model_for_cmaes is defined (after the shear-weighting block above,
        # which reads x0's full-length physical tail to find phi0 and must
        # not see a reduced tail). Physics is always the tail of x0/bounds
        # regardless of the resolved scaling mode (per-angle, fixed-constant,
        # averaged, or broadcast).
        # ==========================================================================
        from xpcsjax.optimization.nlsq.parameter_utils import (
            resolve_optimized_physical_parameters,
            strip_by_mask,
        )

        physical_names = _get_physical_param_names(analysis_mode)
        resolved_physical = None
        if HAS_PARAMETER_MANAGER:
            resolved_physical = resolve_optimized_physical_parameters(
                param_manager,
                physical_names,
                values_full=x0[-n_physical:],
                lower_full=bounds[0][-n_physical:],
                upper_full=bounds[1][-n_physical:],
                # The vector's scaling head depends on the mode; read the configured pair.
                scaling_lower=np.array(
                    [b["min"] for b in param_manager.get_parameter_bounds(["contrast", "offset"])]
                ),
                scaling_upper=np.array(
                    [b["max"] for b in param_manager.get_parameter_bounds(["contrast", "offset"])]
                ),
            )
            # Held slots (equal bounds, fixed or excluded physics) leave the optimizer
            # vector: head = scaling slots, tail = physics.
            _n_head = len(x0) - n_physical
            _head_free = np.ones(_n_head, dtype=bool)
            _head_values = np.asarray(x0[:_n_head], dtype=np.float64)
            _head_hold = resolved_physical.head_hold(_n_head) if _n_head else None
            if _head_hold is not None:
                _head_free = _head_hold[0]
                _head_values = np.where(_head_free, _head_values, _head_hold[1])
            if not (resolved_physical.free_mask.all() and _head_free.all()):
                _cmaes_free_mask = np.concatenate([_head_free, resolved_physical.free_mask])
                _cmaes_full_values = np.concatenate([_head_values, resolved_physical.values_full])
                _x0_full = _cmaes_full_values.copy()
                _x0_full[_cmaes_free_mask] = np.asarray(x0)[_cmaes_free_mask]
                x0 = strip_by_mask(_x0_full, _cmaes_free_mask)
                bounds = (
                    strip_by_mask(bounds[0], _cmaes_free_mask),
                    strip_by_mask(bounds[1], _cmaes_free_mask),
                )
            # Frozen (fixed-constant) scaling is not in the vector: a held slot overrides
            # the quantile estimate in the frozen arrays the model and the result use.
            if use_fixed_scaling and fixed_contrast_per_angle is not None:
                # The frozen arrays are sorted-unique sized (duplicate phi rows share a slot).
                _n_fixed = len(fixed_contrast_per_angle)
                _frozen_hold = resolved_physical.head_hold(2 * _n_fixed)
                if _frozen_hold is not None:
                    from xpcsjax.optimization.nlsq.data_prep import rows_to_sorted_phi_index

                    fixed_contrast_per_angle = np.where(
                        _frozen_hold[0][:_n_fixed],
                        np.asarray(fixed_contrast_per_angle, dtype=float),
                        _frozen_hold[1][:_n_fixed],
                    )
                    fixed_offset_per_angle = np.where(
                        _frozen_hold[0][_n_fixed:],
                        np.asarray(fixed_offset_per_angle, dtype=float),
                        _frozen_hold[1][_n_fixed:],
                    )
                    _row_to_sorted = rows_to_sorted_phi_index(phi_angles)
                    fixed_contrast_jax = jnp.asarray(fixed_contrast_per_angle[_row_to_sorted])
                    fixed_offset_jax = jnp.asarray(fixed_offset_per_angle[_row_to_sorted])

        # Per-angle scaling slots are stored in SORTED-unique phi order (every other
        # homodyne path, viz and fit_quality assume it); phi_indices index data rows.
        # Duplicate angles keep the row-indexed slots (one slot per row).
        from xpcsjax.optimization.nlsq.data_prep import rows_to_sorted_phi_index

        scaling_slot_indices = (
            jnp.asarray(rows_to_sorted_phi_index(phi_angles))[phi_indices]
            if len(np.unique(np.asarray(phi_angles))) == n_phi
            else phi_indices
        )

        def model_for_cmaes(xdata_rows: Any, *params: Any) -> Any:
            """JAX-traceable model function wrapper for CMA-ES.

            ``xdata_rows`` holds the row indices (into the flattened data) to evaluate: nlsq
            hands the model one ``data_chunk_size`` block at a time, and the prediction must
            have one entry per row of that block.

            Uses pure JAX operations to allow JIT compilation by NLSQ's CMAESOptimizer.
            Element-wise mode is triggered automatically when len(t1) > 2000.

            In constant mode:
            - averaged: 9 parameters [contrast, offset, *physical]
            - constant: 7 parameters [*physical] (scaling from fixed arrays)
            """
            params_array = jnp.asarray(params)
            rows = jnp.asarray(xdata_rows).astype(jnp.result_type(int))

            # Extract per-angle scaling and physical params using JAX operations
            # Four modes:
            # 1. effective_per_angle_scaling=True: params = [contrast(n_phi), offset(n_phi), physical]
            # 2. use_fixed_scaling=True: params = [physical] (7 params, scaling from fixed arrays)
            # 3. use_averaged_scaling=True: params = [contrast, offset, physical] (9 params, broadcast)
            # 4. Neither: params = [contrast, offset, physical], broadcast to all angles
            if effective_per_angle_scaling:
                contrasts = params_array[:n_phi]
                offsets = params_array[n_phi : 2 * n_phi]
                physical = params_array[2 * n_phi :]
            elif use_fixed_scaling:
                # FIXED CONSTANT MODE: 7 physical params only
                # Use pre-computed fixed per-angle scaling arrays
                contrasts = fixed_contrast_jax
                offsets = fixed_offset_jax
                physical = params_array  # All params are physical
            elif use_averaged_scaling:
                # AUTO AVERAGED MODE: 9 parameters [contrast, offset, *physical]
                # Broadcast single contrast/offset to all angles
                contrasts = jnp.full(n_phi, params_array[0])
                offsets = jnp.full(n_phi, params_array[1])
                physical = params_array[2:]
            else:
                # Fallback: broadcast single contrast/offset to all angles
                contrasts = jnp.full(n_phi, params_array[0])
                offsets = jnp.full(n_phi, params_array[1])
                physical = params_array[2:]

            # Map per-angle contrast/offset to each data point
            # Only optimizer-owned per-angle slots (individual) are sorted-phi ordered;
            # frozen (constant) arrays were already remapped to data-row order above, and
            # averaged scaling is a broadcast scalar.
            _slot_idx = scaling_slot_indices if effective_per_angle_scaling else phi_indices
            contrast_per_point = contrasts[_slot_idx[rows]]
            offset_per_point = offsets[_slot_idx[rows]]

            # Use element-wise g1 computation (triggered when len > 2000)
            # This is a pure JAX function that can be JIT-traced.
            # time_grid=t1_grid covers the full unique-time range so the
            # element-wise integral is not silently truncated at the
            # hardcoded 10001-point fallback grid (see docstring above).
            g1_all = _compute_g1_total_core(
                physical,
                t1_all[rows],
                t2_all[rows],
                phi_values[rows],
                wavevector_q_squared_half_dt,
                sinc_prefactor,
                dt_val,
                time_grid=t1_time_grid,
            )

            # Compute g2 = offset + contrast * g1^2
            return offset_per_point + contrast_per_point * g1_all**2

        if _cmaes_free_mask is not None:
            from xpcsjax.optimization.nlsq.parameter_utils import restore_by_mask_jax

            _base_model_for_cmaes = model_for_cmaes
            _n_full_cmaes = int(_cmaes_free_mask.size)

            def model_for_cmaes(xdata_rows: Any, *params: Any) -> Any:
                full_params = restore_by_mask_jax(
                    jnp.stack(params), _cmaes_full_values, _cmaes_free_mask
                )
                return _base_model_for_cmaes(
                    xdata_rows, *[full_params[i] for i in range(_n_full_cmaes)]
                )

        # xdata is the row index of each observation: the model evaluates only the rows it is
        # given, so a chunked search (cmaes.data_chunk_size) sees one prediction per target.
        # (A bug fix: the model used to ignore xdata and return every row for each chunk, which
        # failed every chunked search, whatever the loss.)
        # 1D to match NLSQ curve_fit's expected shape for refinement.
        xdata = np.arange(n_data, dtype=np.float64)

        # ======================================================================
        # PHASE 1: NLSQ WARM-START
        # ======================================================================
        # Run a quick NLSQ fit first to provide CMA-ES with an informed
        # starting point. This prevents CMA-ES from wasting generations
        # in poor regions of parameter space.
        # ======================================================================
        nlsq_warmstart_chi2 = float("inf")
        nlsq_warmstart_cost: float | None = None  # configured-loss cost; the SSR gates stay apart
        nlsq_warmstart_params = None
        nlsq_warmstart_cov = None
        nlsq_warmstart_converged = False
        x0_start = np.clip(np.asarray(x0, dtype=np.float64), bounds[0], bounds[1])

        def _original_start_cost() -> tuple[float, float]:
            """Sum of squares and configured-loss cost of the original start (``inf``: ineligible)."""
            start_residuals = ydata - np.asarray(model_for_cmaes(xdata, *x0_start))
            if sigma_flat is not None:
                start_residuals = start_residuals / sigma_flat
            chi2 = float(np.sum(start_residuals**2))
            cost = (
                chi2
                if wrapper.config.loss == "linear"
                else host_cost(start_residuals, wrapper.config.loss)
            )
            return chi2, cost if np.isfinite(cost) else float("inf")

        warmstart_enabled = cmaes_dict.get("nlsq_warmstart", True)
        if warmstart_enabled:
            logger.info("[CMA-ES] Phase 1: Running NLSQ warm-start...")
            try:
                warmstart_result = wrapper._run_nlsq_refinement(
                    model_func=model_for_cmaes,
                    xdata=xdata,
                    ydata=ydata,
                    p0=x0,
                    bounds=bounds,
                    sigma=sigma_flat,
                    loss=wrapper.config.loss,  # the warm start always follows `loss`
                )
                # A bounded loss keeps its cost finite where the sum of squares overflows: a robust
                # warm start seeds or wins the search only with finite parameters, chi-squared and
                # configured-loss cost (``linear``: as before).
                _warm_cost = warmstart_result.get("cost")
                _warm_eligible = wrapper.config.loss == "linear" or (
                    warmstart_result["chi_squared"] is not None
                    and _warm_cost is not None
                    and bool(np.all(np.isfinite(np.asarray(warmstart_result["popt"]))))
                    and bool(np.isfinite(warmstart_result["chi_squared"]))
                    and bool(np.isfinite(_warm_cost))
                )
                if wrapper.config.loss != "linear" and _warm_eligible:
                    # A warm start that costs more than the original start, in the configured
                    # loss, is no better a seed (its sum of squares may still be lower).
                    _orig_cost = _original_start_cost()[1]
                    _warm_eligible = not np.isfinite(_orig_cost) or float(
                        _warm_cost
                    ) <= _orig_cost * (1.0 + _START_COST_RTOL)
                if (
                    warmstart_result["adoptable"]
                    and warmstart_result["chi_squared"] is not None
                    and _warm_eligible
                ):
                    nlsq_warmstart_chi2 = warmstart_result["chi_squared"]
                    nlsq_warmstart_cost = warmstart_result.get("cost")
                    nlsq_warmstart_params = warmstart_result["popt"]
                    nlsq_warmstart_cov = warmstart_result["pcov"]
                    nlsq_warmstart_converged = bool(warmstart_result["success"])
                    # Use NLSQ solution as CMA-ES starting point
                    x0 = np.asarray(nlsq_warmstart_params)
                    logger.info(
                        f"[CMA-ES] NLSQ warm-start succeeded: chi2={nlsq_warmstart_chi2:.4e}, "
                        f"using as CMA-ES starting point"
                    )
                else:
                    logger.info(
                        "[CMA-ES] NLSQ warm-start did not improve fit, "
                        "using original starting point"
                    )
            except InstrumentSettingsError:
                raise  # a configuration error, not a failed warm start
            except (ValueError, RuntimeError, TypeError, OSError, MemoryError) as e:
                logger.warning(f"[CMA-ES] NLSQ warm-start failed: {e}")

        # ======================================================================
        # PHASE 2: CMA-ES GLOBAL SEARCH (with auto-skip)
        # ======================================================================
        # When warm-start achieves a good fit (reduced chi2 < threshold), skip
        # the expensive CMA-ES global search. CMA-ES with warm-start sigma is
        # a local refinement that rarely improves on a good NLSQ solution.
        skip_cmaes = False
        warmstart_skip_threshold = cmaes_dict.get(
            "warmstart_skip_threshold",
            getattr(nlsq_config, "cmaes_warmstart_skip_threshold", 5.0),
        )
        warmstart_auto_skip = cmaes_dict.get(
            "warmstart_auto_skip",
            getattr(nlsq_config, "cmaes_warmstart_auto_skip", True),
        )

        if (
            warmstart_auto_skip
            and nlsq_warmstart_params is not None
            and nlsq_warmstart_chi2 < float("inf")
        ):
            # Compute reduced chi-squared for auto-skip decision
            # Guard: if DOF <= 0 (more params than data), never skip CMA-ES
            n_data_eff = len(ydata) - len(x0)
            if n_data_eff <= 0:
                warmstart_reduced_chi2 = float("inf")
            else:
                # When sigma is a default placeholder, chi2 is inflated by
                # 1/sigma^2 relative to unweighted residuals. Undo this
                # inflation using the known base sigma value directly, not the
                # post-shear-weighted sigma_flat. Shear weighting is intentional
                # physics that should remain in chi2 — only the arbitrary
                # default inflation needs to be removed.
                effective_chi2 = nlsq_warmstart_chi2
                if _sigma_is_default:
                    effective_chi2 = nlsq_warmstart_chi2 * _DEFAULT_SIGMA**2
                warmstart_reduced_chi2 = effective_chi2 / n_data_eff
            if warmstart_reduced_chi2 < warmstart_skip_threshold:
                skip_cmaes = True
                logger.info(
                    f"[CMA-ES] Auto-skip: NLSQ warm-start reduced chi2="
                    f"{warmstart_reduced_chi2:.4f} < threshold="
                    f"{warmstart_skip_threshold:.1f}. Skipping CMA-ES global search."
                    f"{' (chi2 sigma-normalized for default sigma)' if _sigma_is_default else ''}"
                )

        if skip_cmaes:
            # Build a CMAESResult directly from warm-start
            cmaes_result = CMAESResult(
                parameters=nlsq_warmstart_params,
                covariance=nlsq_warmstart_cov,
                chi_squared=nlsq_warmstart_chi2,
                success=True,
                diagnostics={
                    "ranking_cost": nlsq_warmstart_cost,
                    "selected": "nlsq_warmstart_auto_skip",
                    "converged": nlsq_warmstart_converged,
                    "warmstart_reduced_chi2": warmstart_reduced_chi2,
                    "warmstart_raw_chi2": nlsq_warmstart_chi2,
                    "warmstart_skip_threshold": warmstart_skip_threshold,
                    "sigma_is_default": _sigma_is_default,
                    "cmaes_skipped": True,
                },
                method_used="nlsq_warmstart",
                nlsq_refined=True,
                message=(
                    f"CMA-ES skipped: warm-start reduced chi2="
                    f"{warmstart_reduced_chi2:.4f} < {warmstart_skip_threshold:.1f}"
                ),
            )
        else:
            logger.info("[CMA-ES] Phase 2: Running CMA-ES global optimization...")
            cmaes_result = wrapper.fit(
                model_func=model_for_cmaes,
                xdata=xdata,
                ydata=ydata,
                p0=x0,
                bounds=bounds,
                sigma=sigma_flat,
                warmstart_chi2=nlsq_warmstart_chi2,
                warmstart_cost=nlsq_warmstart_cost,
            )

        # ======================================================================
        # PHASE 3: COMPARE AND SELECT BEST RESULT
        # ======================================================================
        # If NLSQ warm-start produced a better result than CMA-ES + refinement,
        # use the NLSQ result instead. This ensures CMA-ES never degrades
        # the solution quality compared to direct NLSQ.
        # ======================================================================
        # NaN-safe: a non-finite CMA-ES chi2 must never win, because
        # `finite < nan` is False under IEEE-754 and would silently ship the NaN
        # result tagged as converged. Mirrors heterodyne's `_escape_keeps_candidate`.
        # Ranked by the configured loss: the cost of each side (the sum of squares under
        # ``linear``, or when either side carries no cost). ``chi_squared`` stays the SSR.
        _loss = wrapper.config.loss
        _cmaes_chi2 = float(cmaes_result.chi_squared)
        _rank_warm, _rank_cmaes = ranked_pair(
            _loss,
            nlsq_warmstart_chi2,
            nlsq_warmstart_cost,
            _cmaes_chi2,
            cmaes_result.diagnostics.get("ranking_cost"),
        )
        _cmaes_wins = (
            np.isfinite(_cmaes_chi2) and np.isfinite(_rank_cmaes) and not (_rank_warm < _rank_cmaes)
        )
        if nlsq_warmstart_params is not None and not _cmaes_wins:
            logger.info(
                f"[CMA-ES] NLSQ warm-start result is better: "
                f"NLSQ {_loss} cost={_rank_warm:.4e} < "
                f"CMA-ES {_loss} cost={_rank_cmaes:.4e}. "
                f"Using NLSQ solution."
            )
            # Replace CMA-ES result with NLSQ warm-start result
            cmaes_result = CMAESResult(
                parameters=nlsq_warmstart_params,
                covariance=nlsq_warmstart_cov,
                chi_squared=nlsq_warmstart_chi2,
                success=True,
                diagnostics={
                    **cmaes_result.diagnostics,
                    "ranking_cost": nlsq_warmstart_cost,
                    "selected": "nlsq_warmstart",
                    "converged": nlsq_warmstart_converged,
                    "cmaes_chi_squared": cmaes_result.chi_squared,
                    "nlsq_warmstart_chi_squared": nlsq_warmstart_chi2,
                },
                method_used="cmaes",
                nlsq_refined=True,
                message=(
                    "NLSQ warm-start selected over CMA-ES (lower "
                    + (
                        "chi-squared"
                        if _loss == "linear"
                        or nlsq_warmstart_cost is None
                        or cmaes_result.diagnostics.get("ranking_cost") is None
                        else f"{_loss} cost"
                    )
                    + ")"
                ),
            )
        else:
            if nlsq_warmstart_params is not None:
                if cmaes_result.diagnostics.get("cmaes_skipped"):
                    # CMA-ES was auto-skipped: cmaes_result was built directly
                    # from the warm-start, so the two chi2 are byte-identical and
                    # there is no distinct CMA-ES result to compare against.
                    logger.info(
                        f"[CMA-ES] CMA-ES skipped; kept NLSQ warm-start: "
                        f"chi2={nlsq_warmstart_chi2:.4e}"
                    )
                else:
                    logger.info(
                        f"[CMA-ES] CMA-ES result is better: "
                        f"CMA-ES {_loss} cost={_rank_cmaes:.4e} <= "
                        f"NLSQ {_loss} cost={_rank_warm:.4e}"
                    )

        # A search that ends worse than the values it started from is no answer.
        if cmaes_result.diagnostics.get("selected") not in (
            "nlsq_warmstart",
            "nlsq_warmstart_auto_skip",
        ):
            start_chi2, start_cost = _original_start_cost()  # inf cost: the guard does not apply
            _rank_start, _rank_search = ranked_pair(
                _loss,
                start_chi2,
                start_cost,
                cmaes_result.chi_squared,
                cmaes_result.diagnostics.get("ranking_cost"),
            )
            if (
                np.isfinite(start_chi2)
                and np.isfinite(_rank_start)
                and not (_rank_search <= _rank_start)
            ):
                logger.warning(
                    f"[CMA-ES] Search ended worse than the starting values "
                    f"({_loss} cost={_rank_search:.4e} against {_rank_start:.4e}); "
                    "returning the starting values, marked failed."
                )
                cmaes_result = CMAESResult(
                    parameters=x0_start,
                    covariance=None,
                    chi_squared=start_chi2,
                    success=False,
                    diagnostics={
                        **cmaes_result.diagnostics,
                        "ranking_cost": start_cost,
                        "selected": "start",
                        "converged": False,
                        "cmaes_chi_squared": cmaes_result.chi_squared,
                    },
                    method_used="cmaes",
                    nlsq_refined=False,
                    message="The search ended worse than the starting values",
                )

        execution_time = time.time() - start_time

        # ==========================================================================
        # RESTORE FIXED PHYSICAL PARAMETERS
        # ==========================================================================
        # Restore only the FINAL cmaes_result -- after skip/no-skip convergence
        # AND after Phase 3's result-selection has fully resolved. Phase 3 can
        # replace cmaes_result wholesale with a still-reduced-length result
        # built from nlsq_warmstart_params; restoring any earlier would leave
        # that replacement reduced-length all the way to final_params below.
        # ==========================================================================
        if _cmaes_free_mask is not None:
            from xpcsjax.optimization.nlsq.parameter_utils import restore_by_mask_numpy

            cmaes_result.parameters = restore_by_mask_numpy(
                cmaes_result.parameters, _cmaes_full_values, _cmaes_free_mask
            )
            if cmaes_result.covariance is not None:
                n_full = _cmaes_free_mask.size
                full_cov = np.zeros((n_full, n_full))
                free_idx = np.where(_cmaes_free_mask)[0]
                full_cov[np.ix_(free_idx, free_idx)] = cmaes_result.covariance
                cmaes_result.covariance = full_cov

        # ==========================================================================
        # EXPAND CONSTANT MODE RESULTS
        # ==========================================================================
        # If constant mode was used, expand 9 params [contrast, offset, *physical]
        # back to 2*n_phi + 7 for consistency with per_angle_scaling=True expectations.
        # The single contrast/offset are broadcast to all angles.
        # ==========================================================================
        final_params = np.asarray(cmaes_result.parameters)
        final_covariance = cmaes_result.covariance

        if use_constant_mode and per_angle_scaling:
            # use_constant is an umbrella over fixed-constant AND averaged scaling.
            # The two sub-modes hand back DIFFERENT optimizer-vector layouts, so the
            # post-solve expansion must branch on the resolved sub-mode:
            #   - fixed-constant (use_fixed_scaling): vector is physics-only
            #     (n_physical); per-angle scaling was FROZEN during the solve.
            #   - averaged (use_averaged_scaling): vector is [contrast, offset,
            #     physical] (n_physical + 2); single scaling broadcast to all angles.
            n_before = len(final_params)
            n_expanded = 2 * n_phi + n_physical
            _expand_mode_label = _broadcast_scaling_mode_label(use_averaged_scaling)

            if use_fixed_scaling:
                # FIXED CONSTANT MODE: the optimizer never saw contrast/offset as
                # free parameters, so final_params is physics-only. Reconstruct the
                # dense per-angle layout by prepending the SAME frozen per-angle
                # scaling the model used (fixed_contrast_jax/fixed_offset_jax ==
                # jnp.asarray(fixed_contrast_per_angle/fixed_offset_per_angle)).
                final_params = np.concatenate(
                    [
                        np.asarray(fixed_contrast_per_angle, dtype=float),
                        np.asarray(fixed_offset_per_angle, dtype=float),
                        final_params,
                    ]
                )
                logger.info(
                    f"Expanding {_expand_mode_label} mode results: {n_before} -> "
                    f"{len(final_params)} parameters (frozen per-angle scaling)"
                )

                # Covariance: frozen scaling has ZERO degrees of freedom, so the
                # 2*n_phi scaling block carries no variance and no cross-covariance
                # with the physics block. final_covariance here is the
                # (n_physical, n_physical) physics covariance from the solve.
                # Sized by the frozen arrays (sorted-unique), not the row count.
                if final_covariance is not None:
                    _n_fz = len(fixed_contrast_per_angle)
                    phys_cov = np.asarray(final_covariance)
                    expanded_cov = np.zeros((2 * _n_fz + n_physical, 2 * _n_fz + n_physical))
                    k = min(n_physical, phys_cov.shape[0])
                    expanded_cov[2 * _n_fz : 2 * _n_fz + k, 2 * _n_fz : 2 * _n_fz + k] = phys_cov[
                        :k, :k
                    ]
                    final_covariance = expanded_cov
            else:
                # AUTO AVERAGED MODE: expand 9 params [contrast, offset, *physical]
                # to per-angle format (single contrast/offset broadcast to all
                # angles).
                from xpcsjax.optimization.nlsq.data_prep import (
                    expand_per_angle_parameters,
                )

                expanded = expand_per_angle_parameters(
                    final_params,
                    None,
                    n_phi,
                    n_physical,
                )
                final_params = expanded.params
                logger.info(
                    f"Expanding {_expand_mode_label} mode results: {n_before} -> "
                    f"{len(final_params)} parameters (broadcast contrast={final_params[0]:.4f}, offset={final_params[n_phi]:.4f})"
                )

                # Expand covariance matrix if available
                # The covariance for single contrast/offset must be broadcast to
                # per-angle.
                if final_covariance is not None:
                    expanded_cov = np.zeros((n_expanded, n_expanded))

                    # Original layout: [contrast, offset, physical(7)]
                    # Expanded layout: [contrast(n_phi), offset(n_phi), physical(7)]

                    # Contrast block: all entries = contrast_var (perfectly
                    # correlated since all angles share a single source parameter)
                    contrast_var = final_covariance[0, 0]
                    expanded_cov[:n_phi, :n_phi] = contrast_var

                    # Offset block: all entries = offset_var (perfectly correlated)
                    offset_var = final_covariance[1, 1]
                    expanded_cov[n_phi : 2 * n_phi, n_phi : 2 * n_phi] = offset_var

                    # Cross contrast-offset block
                    contrast_offset_cov = final_covariance[0, 1]
                    expanded_cov[:n_phi, n_phi : 2 * n_phi] = contrast_offset_cov
                    expanded_cov[n_phi : 2 * n_phi, :n_phi] = contrast_offset_cov

                    # Physical params block: direct slice copy
                    # Original indices [2:2+n_physical] -> expanded indices [2*n_phi:]
                    expanded_cov[2 * n_phi :, 2 * n_phi :] = final_covariance[
                        2 : 2 + n_physical, 2 : 2 + n_physical
                    ]

                    # Cross contrast-physical and offset-physical covariance
                    # Each physical param has one covariance value broadcast to all
                    # angles
                    for i in range(n_physical):
                        expanded_cov[:n_phi, 2 * n_phi + i] = final_covariance[0, 2 + i]
                        expanded_cov[2 * n_phi + i, :n_phi] = final_covariance[0, 2 + i]
                        expanded_cov[n_phi : 2 * n_phi, 2 * n_phi + i] = final_covariance[1, 2 + i]
                        expanded_cov[2 * n_phi + i, n_phi : 2 * n_phi] = final_covariance[1, 2 + i]

                    final_covariance = expanded_cov

        # Convert CMAESResult to OptimizationResult.
        # Reduced-chi2 DOF must reflect the EFFECTIVE constrained-model parameter
        # count, not the dense expanded length. Fixed-constant mode freezes the
        # per-angle scaling (zero scaling DOF), so the expanded 2*n_phi scaling
        # slots over-count n_params and bias reduced_chi2 high. Mirror the shared
        # authority the out-of-core / streaming / stratified result builders use.
        if use_constant_mode and per_angle_scaling:
            from xpcsjax.optimization.nlsq.per_angle_mode import (
                effective_constrained_dof,
            )

            _resolved_mode = _broadcast_scaling_mode_label(use_averaged_scaling)
            n_params = effective_constrained_dof(_resolved_mode, n_phi=n_phi, n_physical=n_physical)
            # None == individual mode (dense optimizer vector); the documented
            # contract is to fall back to the caller's len(popt). This branch
            # resolves only to averaged/constant, but keep the guard honest.
            if n_params is None:
                n_params = len(final_params)
        else:
            n_params = len(final_params)
        if _cmaes_free_mask is not None:
            # Restored held slots were never estimated: no DOF. One held slot of the
            # averaged scaling stands for n_phi angles of the expanded model.
            n_head_held = int((~_head_free).sum())
            n_params -= int((~resolved_physical.free_mask).sum()) + n_head_held * (
                n_phi if use_constant_mode and per_angle_scaling else 1
            )
        # An underdetermined fit (n_params >= n_data) has no meaningful dof;
        # flooring it to 1 would let a trivially-small SSR mint a confidently
        # "good" quality_flag for a statistically meaningless fit. Mirrors
        # wrapper.py's _safe_reduced_chi_squared.
        dof = n_data - n_params
        reduced_chi_squared = cmaes_result.chi_squared / dof if dof > 0 else float("inf")

        # Determine quality flag using reduced chi-squared thresholds
        # consistent with NLSQWrapper's 3-level system (wrapper.py:3577-3583)
        from xpcsjax.optimization.nlsq.results import (
            fit_has_structured_misfit,
            fit_lost_diffusion_term,
            flag_unexplained_fit,
            quality_flag_from_reduced_chi2,
            sigma_basis_of,
        )

        quality_flag = quality_flag_from_reduced_chi2(reduced_chi_squared)
        if cmaes_result.diagnostics.get("selected") == "start":
            quality_flag = "poor"

    except (InstrumentSettingsError, AntiDegeneracyConfigError):
        raise  # configuration error, not a solver failure
    except ValueError as e:
        if (
            "per_angle_mode" in str(e)
            or "fixed_parameters" in str(e)
            or "active_parameters" in str(e)
        ):
            # Config rejection (Phase 6 per_angle_mode resolver, or
            # resolve_optimized_physical_parameters's fixed_parameters/
            # active_parameters guards -- scaling-name, unrecognized-name,
            # zero-varying, or unrecognized active-parameter), not a solver
            # failure. Every one of that resolver's ValueError messages
            # contains "fixed_parameters" or "active_parameters". Without
            # this branch these config-validation errors were silently
            # downgraded into a generic "CMA-ES optimization failed" result
            # below -- the exact "raise loudly, don't silently no-op"
            # contract this plan exists to establish, inverted on this one
            # tier (dev-suite:review-pr finding).
            raise
        execution_time = time.time() - start_time
        logger.error(f"CMA-ES optimization failed: {e}")
        return _cmaes_failed_result(
            _cmaes_live_vector(x0, _cmaes_full_values, _cmaes_free_mask),
            execution_time,
            e,
            _held_physical,
        )
    except (RuntimeError, TypeError, OSError, MemoryError) as e:
        execution_time = time.time() - start_time
        logger.error(f"CMA-ES optimization failed: {e}")
        return _cmaes_failed_result(
            _cmaes_live_vector(x0, _cmaes_full_values, _cmaes_free_mask),
            execution_time,
            e,
            _held_physical,
        )
    else:
        # Result construction below is intentionally OUTSIDE the except clauses
        # above: a ValueError raised here (e.g. OptimizationResult.__post_init__
        # rejecting a shape/invariant mismatch) is a real bug in this function,
        # not a solver failure, and must propagate rather than being silently
        # downgraded into a generic "CMA-ES optimization failed" result.

        # `n_params` above is the EFFECTIVE constrained DOF (used only for
        # reduced-chi2 and the diagnostics banner). The result's
        # uncertainties/covariance, however, must match the dense parameter
        # VECTOR (`final_params`), which fixed-constant / averaged modes expanded
        # to `2*n_phi + n_physical`. When the solve carried no covariance (e.g. a
        # CMA-ES global search with no L-M refinement -> `pcov` is None), the
        # placeholders must be sized by `len(final_params)`, not `n_params` —
        # otherwise OptimizationResult.__post_init__ raises a shape ValueError
        # that the surrounding `except` silently downgrades into a failed result.
        result_param_count = len(final_params)
        # ONE covariance rule (covariance.finalize_covariance): a CMA-ES result
        # without an L-M refinement (or with a singular one) has no measured
        # covariance -> all-NaN + covariance_is_placeholder, never zeros/identity.
        # (A refined, fixed-parameter covariance carries structural zero rows;
        # those reach here only after the block fill above, so judge the free
        # block: any NaN/inf, or a negative variance, is a placeholder.)
        if final_covariance is None:
            _cm_cov, _cm_unc, _cm_ph = finalize_covariance(None, result_param_count)
        else:
            _cm_cov = np.asarray(final_covariance, dtype=np.float64)
            _d = np.diag(_cm_cov)
            _cm_ph = bool((not np.all(np.isfinite(_cm_cov))) or np.any(_d < 0.0))
            if _cm_ph:
                _cm_cov, _cm_unc, _ = finalize_covariance(None, result_param_count)
            else:
                _cm_unc = np.sqrt(np.clip(_d, 0.0, None))
        from xpcsjax.optimization.nlsq.parameter_utils import zero_fixed_uncertainties

        _cm_unc = zero_fixed_uncertainties(_cm_unc, resolved_physical)
        result = OptimizationResult(
            parameters=final_params,
            uncertainties=_cm_unc,
            covariance=_cm_cov,
            chi_squared=cmaes_result.chi_squared,
            reduced_chi_squared=reduced_chi_squared,
            # The honest verdict when the wrapper recorded one; ``success`` alone
            # is also true for a kept-but-unconverged refinement.
            convergence_status=(
                "converged"
                if cmaes_result.diagnostics.get("converged", cmaes_result.success)
                else "failed"
            ),
            iterations=cmaes_result.diagnostics.get("generations", 0),
            execution_time=execution_time,
            device_info={
                "device": "cpu",
                "method": "cmaes",
                "adapter": "CMAESWrapper",
                "preset": cmaes_config.preset,
                "nlsq_refined": cmaes_result.nlsq_refined,
                "restarts": cmaes_result.diagnostics.get("restarts", 0),
                "evaluations": cmaes_result.diagnostics.get("evaluations", 0),
                "anti_degeneracy_constant_mode": use_constant_mode,
                "fixed_per_angle_scaling": fixed_contrast_per_angle is not None,
                "cmaes_params": len(cmaes_result.parameters),
                "final_params": n_params,
                # Warm start and global search both divide by this sigma.
                "sigma_basis": sigma_basis_of(sigma, _sigma_is_default)
                + ("+shear_weights" if _sigma_shear_weighted else ""),
            },
            recovery_actions=[],
            quality_flag=quality_flag,
            nlsq_diagnostics={"covariance_is_placeholder": bool(_cm_ph)},
        )
        flag_unexplained_fit(
            result,
            g2,
            diffusion_lost=fit_lost_diffusion_term(result, n_physical, t1, dt_val),
            structured_misfit=fit_has_structured_misfit(
                result,
                n_physical,
                types.SimpleNamespace(phi=phi_angles, g2=g2, t1=t1, t2=t2, q=q, L=L_val, dt=dt_val),
            ),
        )

        logger.info("=" * 60)
        logger.info("CMA-ES OPTIMIZATION COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Status: {'SUCCESS' if result.success else 'FAILED'}")
        logger.info(f"Generations: {result.iterations}")
        logger.info(f"Execution time: {execution_time:.3f}s")
        logger.info(f"chi2 = {result.chi_squared:.6e}")
        logger.info(f"Reduced chi2 = {result.reduced_chi_squared:.6f}")
        logger.info(f"L-M refined: {cmaes_result.nlsq_refined}")
        if use_constant_mode:
            logger.info(
                _anti_degeneracy_mode_summary(
                    use_averaged_scaling=use_averaged_scaling,
                    n_optimized=len(cmaes_result.parameters),
                    n_total=n_params,
                )
            )

        return result
