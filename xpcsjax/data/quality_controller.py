"""Data quality controller for the XPCS loading pipeline.

Comprehensive data quality control system that integrates validation throughout
the data loading workflow. Provides real-time quality assessment, auto-repair
capabilities, and progressive quality control for XPCS data.

Architecture: Raw Data -> Basic Validation -> Filtering -> Filter Validation ->
Preprocessing -> Transform Validation -> Final Validation -> Quality Report.

Key features
------------
- Real-time quality assessment integration at each loading stage
- Progressive quality control system with configurable thresholds
- Auto-repair and enhancement capabilities
- Quality-based recommendations for processing settings
- Adaptive processing with fallback strategies
- Comprehensive quality metrics dashboard
- Exportable quality assessment reports

Notes
-----
The quality control pipeline runs in four stages:

1. Raw Data: basic format and integrity validation.
2. Filtered Data: validate filtering did not remove too much data.
3. Preprocessed Data: validate transformations preserved physics.
4. Final Data: comprehensive quality assessment for analysis readiness.
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# numpy, jax, xpcsjax.utils.logging, and xpcsjax.data.validation are all
# pyproject.toml hard dependencies / in-tree modules (2026-09-15 review,
# finding B3) — none of these imports can fail in any supported install.
import jax.numpy as jnp
import numpy as np

from xpcsjax.config.types import dict_section
from xpcsjax.core.diagonal_correction import _is_jax_array
from xpcsjax.data.validation import (
    ValidationIssue,
    validate_xpcs_data,
)
from xpcsjax.utils.logging import get_logger, log_performance

logger = get_logger(__name__)


def _writable(arr: np.ndarray) -> np.ndarray:
    """Return ``arr`` itself if writable, else a writable copy (JAX views are read-only)."""
    return arr if arr.flags.writeable else arr.copy()


# Message prefixes of the issues _basic_data_quality_checks emits (re-emitted on revalidation).
_BASIC_CHECK_ISSUE_PREFIXES = ("Unusual correlation values", "Poor matrix symmetry")


class QualityControlStage(Enum):
    """Quality control stage enumeration."""

    RAW_DATA = "raw_data"
    FILTERED_DATA = "filtered_data"
    PREPROCESSED_DATA = "preprocessed_data"
    FINAL_DATA = "final_data"


class QualityLevel(Enum):
    """Quality assessment levels."""

    NONE = "none"
    BASIC = "basic"
    STANDARD = "standard"
    COMPREHENSIVE = "comprehensive"


class RepairStrategy(Enum):
    """Auto-repair strategy levels."""

    DISABLED = "disabled"
    CONSERVATIVE = "conservative"
    AGGRESSIVE = "aggressive"


@dataclass
class QualityMetrics:
    """Comprehensive data quality metrics."""

    overall_score: float = 0.0  # 0-100 quality score

    # Basic data integrity metrics
    finite_fraction: float = 0.0
    shape_consistency: bool = True
    data_range_valid: bool = True

    # Physics-based metrics
    correlation_validity: float = 0.0
    time_consistency: bool = True
    q_range_validity: float = 0.0

    # Statistical metrics
    signal_to_noise: float = 0.0
    correlation_decay: float = 0.0
    symmetry_score: float = 0.0

    # Processing stage metrics
    filtering_efficiency: float = 0.0
    preprocessing_success: bool = True
    transformation_fidelity: float = 0.0

    # Auto-repair metrics
    issues_detected: int = 0
    issues_repaired: int = 0
    repair_success_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert the metrics to a nested dictionary for reporting.

        Returns
        -------
        dict
            Metrics grouped into ``data_integrity``, ``physics_validation``,
            ``statistical_analysis``, ``processing_metrics``, and ``auto_repair``
            sections plus the top-level ``overall_score``.
        """
        return {
            "overall_score": self.overall_score,
            "data_integrity": {
                "finite_fraction": self.finite_fraction,
                "shape_consistency": self.shape_consistency,
                "data_range_valid": self.data_range_valid,
            },
            "physics_validation": {
                "correlation_validity": self.correlation_validity,
                "time_consistency": self.time_consistency,
                "q_range_validity": self.q_range_validity,
            },
            "statistical_analysis": {
                "signal_to_noise": self.signal_to_noise,
                "correlation_decay": self.correlation_decay,
                "symmetry_score": self.symmetry_score,
            },
            "processing_metrics": {
                "filtering_efficiency": self.filtering_efficiency,
                "preprocessing_success": self.preprocessing_success,
                "transformation_fidelity": self.transformation_fidelity,
            },
            "auto_repair": {
                "issues_detected": self.issues_detected,
                "issues_repaired": self.issues_repaired,
                "repair_success_rate": self.repair_success_rate,
            },
        }


@dataclass
class QualityControlResult:
    """Result of quality control assessment."""

    stage: QualityControlStage
    passed: bool
    metrics: QualityMetrics
    issues: list[ValidationIssue] = field(default_factory=list)
    repairs_applied: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    processing_time: float = 0.0

    # Data tracking
    data_shape_before: tuple | None = None
    data_shape_after: tuple | None = None
    data_modified: bool = False

    def get_summary(self) -> dict[str, Any]:
        """Return a concise summary of this quality control result.

        Returns
        -------
        dict
            Stage, pass/fail, overall score, issue/repair/recommendation counts,
            processing time, and whether the data was modified.
        """
        return {
            "stage": self.stage.value,
            "passed": self.passed,
            "overall_score": self.metrics.overall_score,
            "issues_count": len(self.issues),
            "repairs_count": len(self.repairs_applied),
            "recommendations_count": len(self.recommendations),
            "processing_time": self.processing_time,
            "data_modified": self.data_modified,
        }


_AUTO_REPAIR_LEVELS = ("disabled", "conservative", "aggressive")
_AUTO_REPAIR_OFF_ALIASES = ("off", "false", "no", "none")


def _normalize_auto_repair(value: Any) -> str:
    """Map the YAML spellings of ``auto_repair`` onto the three known levels.

    An unquoted ``false``/``off`` parses to a bool and ``null`` to ``None``; all mean "off".
    ``true`` means the default ``conservative``. An unknown string warns and keeps the default.
    """
    if value is False or value is None:
        return "disabled"
    if value is True:
        return "conservative"
    level = str(value).strip().lower()
    if level in _AUTO_REPAIR_OFF_ALIASES:
        return "disabled"
    if level not in _AUTO_REPAIR_LEVELS:
        logger.warning(
            f"Unknown quality_control.auto_repair {value!r}; "
            f"expected one of {_AUTO_REPAIR_LEVELS}. Using 'conservative'."
        )
        return "conservative"
    return level


@dataclass
class QualityControlConfig:
    """Configuration for quality control system."""

    enabled: bool = True
    validation_level: str = "standard"  # none, basic, standard, comprehensive
    auto_repair: str = "conservative"  # disabled, conservative, aggressive

    # Quality thresholds (0-100 scale)
    pass_threshold: float = 50.0
    warn_threshold: float = 70.0
    excellent_threshold: float = 85.0

    # Stage-specific settings
    enable_raw_validation: bool = True
    enable_filtering_validation: bool = True
    enable_preprocessing_validation: bool = True
    enable_final_validation: bool = True

    # Auto-repair settings. repair_nan_values defaults to False (A3): median-
    # filling non-finite values fabricates data indistinguishable from
    # measured values once it reaches the fit; opt in explicitly.
    repair_nan_values: bool = False
    repair_infinite_values: bool = False
    repair_negative_correlations: bool = False  # Conservative default
    repair_format_inconsistencies: bool = True

    # Performance settings
    cache_validation_results: bool = True
    incremental_validation: bool = True
    parallel_validation: bool = False

    # Reporting settings
    generate_reports: bool = True
    export_detailed_reports: bool = False

    @classmethod
    def from_config_dict(cls, config: dict[str, Any]) -> "QualityControlConfig":
        """Build a config from the ``quality_control`` section of a config dict.

        Parameters
        ----------
        config : dict
            Full configuration dictionary; the ``"quality_control"`` sub-dict is
            read (reporting keys may live under a nested ``"reporting"`` block).

        Returns
        -------
        QualityControlConfig
            Populated configuration, falling back to defaults for absent keys.
        """
        # Local import: the optimization package imports back into ``xpcsjax.data``.
        from xpcsjax.optimization.nlsq.heterodyne_config import safe_bool, safe_float

        quality_config = dict_section(config, "quality_control")
        reporting = dict_section(quality_config, "reporting")  # null/non-mapping reads as absent

        def _flag(key: str, default: bool) -> bool:
            return safe_bool(quality_config.get(key), default)

        def _threshold(key: str, default: float) -> float:
            return safe_float(quality_config.get(key), default)

        return cls(
            enabled=_flag("enabled", True),
            validation_level=quality_config.get("validation_level", "standard"),
            auto_repair=_normalize_auto_repair(quality_config.get("auto_repair", "conservative")),
            pass_threshold=_threshold("pass_threshold", 50.0),
            warn_threshold=_threshold("warn_threshold", 70.0),
            excellent_threshold=_threshold("excellent_threshold", 85.0),
            enable_raw_validation=_flag("enable_raw_validation", True),
            enable_filtering_validation=_flag("enable_filtering_validation", True),
            enable_preprocessing_validation=_flag("enable_preprocessing_validation", True),
            enable_final_validation=_flag("enable_final_validation", True),
            repair_nan_values=_flag("repair_nan_values", False),
            repair_infinite_values=_flag("repair_infinite_values", False),
            repair_negative_correlations=_flag("repair_negative_correlations", False),
            repair_format_inconsistencies=_flag("repair_format_inconsistencies", True),
            cache_validation_results=_flag("cache_validation_results", True),
            incremental_validation=_flag("incremental_validation", True),
            parallel_validation=_flag("parallel_validation", False),
            generate_reports=safe_bool(
                reporting.get("generate_reports", quality_config.get("generate_reports")), True
            ),
            export_detailed_reports=safe_bool(
                reporting.get(
                    "export_detailed_reports", quality_config.get("export_detailed_reports")
                ),
                False,
            ),
        )


class DataQualityController:
    """Main quality control orchestrator for XPCS data loading pipeline.

    Provides comprehensive data quality control with progressive validation,
    auto-repair capabilities, and integration with existing filtering and
    preprocessing systems.
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize the data quality controller.

        Parameters
        ----------
        config : dict
            Full configuration dictionary including the ``quality_control``
            section (parsed via :meth:`QualityControlConfig.from_config_dict`).
        """
        self.config = config
        self.quality_config = QualityControlConfig.from_config_dict(config)

        # Initialize validation cache
        self._validation_cache: dict[str, QualityControlResult] = {}

        # Performance tracking
        self._stage_timings: dict[str, float] = {}

        # Genuine pre-filter correlation-matrix count, set by the loader before
        # the FILTERED stage. None when unavailable (e.g. a cache hit), in which
        # case the retention metric reports no measurable loss rather than a
        # bogus ~100% from comparing the already-filtered data against itself.
        self._prefilter_matrix_count: int | None = None

        logger.info(
            f"DataQualityController initialized with validation_level='{self.quality_config.validation_level}', "
            f"auto_repair='{self.quality_config.auto_repair}'",
        )

    @log_performance(threshold=0.1)
    def validate_data_stage(
        self,
        data: dict[str, Any],
        stage: QualityControlStage,
        previous_result: QualityControlResult | None = None,
    ) -> QualityControlResult:
        """Validate data at a pipeline stage with progressive quality control.

        Dispatches to the stage-specific validator, optionally applies
        auto-repair and re-validates, computes the overall score, and records
        recommendations. Validation exceptions are captured into a failing
        result rather than propagated, so the loading pipeline is never aborted
        by a quality probe.

        Parameters
        ----------
        data : dict
            Data dictionary to validate (mutated in place when auto-repair runs).
        stage : QualityControlStage
            Current pipeline stage.
        previous_result : QualityControlResult or None, optional
            Result from the previous stage, used for comparison and incremental
            caching.

        Returns
        -------
        QualityControlResult
            Result with metrics, issues, repairs, and recommendations.

        Examples
        --------
        >>> controller = DataQualityController(config)
        >>> result = controller.validate_data_stage(
        ...     data, QualityControlStage.RAW_DATA
        ... )
        >>> result.passed
        True
        """
        if not self.quality_config.enabled:
            logger.debug("Quality control disabled - creating minimal result")
            return self._create_minimal_result(stage, data)

        start_time = time.time()
        logger.info(f"Starting quality validation for stage: {stage.value}")

        # Check if validation is enabled for this stage
        if not self._is_stage_enabled(stage):
            logger.debug(f"Validation disabled for stage {stage.value}")
            return self._create_minimal_result(stage, data)

        # Key the cache on everything the result depends on, BEFORE auto-repair edits `data`.
        use_lookup = self.quality_config.incremental_validation and previous_result is not None
        use_store = self.quality_config.cache_validation_results
        cache_key = self._cache_key(data, stage, previous_result) if use_lookup or use_store else ""
        # Check cache if incremental validation is enabled
        if use_lookup:
            cached_result = self._check_incremental_cache(data, cache_key)
            if cached_result:
                logger.debug(f"Using cached validation result for stage {stage.value}")
                return cached_result

        # Initialize result
        result = QualityControlResult(
            stage=stage,
            passed=True,
            metrics=QualityMetrics(),
            data_shape_before=self._get_data_shape(data),
        )

        try:
            # Stage-specific validation
            if stage == QualityControlStage.RAW_DATA:
                self._validate_raw_data(data, result)
            elif stage == QualityControlStage.FILTERED_DATA:
                self._validate_filtered_data(data, result, previous_result)
            elif stage == QualityControlStage.PREPROCESSED_DATA:
                self._validate_preprocessed_data(data, result, previous_result)
            elif stage == QualityControlStage.FINAL_DATA:
                self._validate_final_data(data, result, previous_result)

            # Apply auto-repair if enabled and issues found
            if self.quality_config.auto_repair != "disabled" and result.issues:
                data_modified = self._apply_auto_repair(data, result)
                if data_modified:
                    result.data_modified = True
                    result.data_shape_after = self._get_data_shape(data)
                    # Re-validate after repair
                    self._revalidate_after_repair(data, result)

            # Compute overall quality score. A stage validator (e.g.
            # _validate_final_data's analysis-readiness check) may already have
            # set overall_score to a value it wants merged in — max() with it
            # instead of clobbering it, so that merge isn't dead code.
            result.metrics.overall_score = max(
                result.metrics.overall_score,
                self._compute_overall_quality_score(result),
            )

            # Determine pass/fail status. An "error"-severity issue (e.g.
            # preprocessing corruption) always fails the stage outright —
            # the weighted score's flat per-issue penalty is too small to
            # reliably drag a single severe issue below pass_threshold.
            result.passed = result.metrics.overall_score >= self.quality_config.pass_threshold
            if any(issue.severity == "error" for issue in result.issues):
                result.passed = False

            # Generate recommendations
            result.recommendations = self._generate_recommendations(result)

            # Record processing time
            result.processing_time = time.time() - start_time

            # Cache result if enabled
            # A repaired result is never cached: replaying it would report repairs that
            # the (still damaged) caller-owned array did not receive.
            if use_store and not result.data_modified:
                self._cache_result(cache_key, result)

            logger.info(
                f"Quality validation completed for {stage.value}: "
                f"score={result.metrics.overall_score:.1f}, "
                f"passed={result.passed}, "
                f"issues={len(result.issues)}, "
                f"repairs={len(result.repairs_applied)}",
            )

            return result

        except Exception as e:
            logger.error(f"Quality validation failed for stage {stage.value}: {e}")
            result.passed = False
            result.issues.append(
                ValidationIssue(
                    severity="error",
                    category="validation",
                    message=f"Quality validation failed: {str(e)}",
                    recommendation="Check data format and configuration",
                ),
            )
            result.processing_time = time.time() - start_time
            return result

    def _is_stage_enabled(self, stage: QualityControlStage) -> bool:
        """Return whether validation is enabled for the given stage.

        Parameters
        ----------
        stage : QualityControlStage
            Pipeline stage to query.

        Returns
        -------
        bool
            ``True`` if the corresponding ``enable_*`` config flag is set.
        """
        if stage == QualityControlStage.RAW_DATA:
            return self.quality_config.enable_raw_validation
        if stage == QualityControlStage.FILTERED_DATA:
            return self.quality_config.enable_filtering_validation
        if stage == QualityControlStage.PREPROCESSED_DATA:
            return self.quality_config.enable_preprocessing_validation
        if stage == QualityControlStage.FINAL_DATA:
            return self.quality_config.enable_final_validation
        return True  # type: ignore[unreachable]

    def _create_minimal_result(
        self,
        stage: QualityControlStage,
        data: dict[str, Any],
    ) -> QualityControlResult:
        """Build a pass-through result used when validation is skipped.

        Parameters
        ----------
        stage : QualityControlStage
            Stage the result represents.
        data : dict
            Data dictionary (used only to record the input shape).

        Returns
        -------
        QualityControlResult
            A passing result with a perfect score.
        """
        return QualityControlResult(
            stage=stage,
            passed=True,
            metrics=QualityMetrics(overall_score=100.0),
            data_shape_before=self._get_data_shape(data),
        )

    def _get_data_shape(self, data: dict[str, Any]) -> tuple[Any, ...]:
        """Return a shape summary of the data for change tracking.

        Parameters
        ----------
        data : dict
            Data dictionary containing ``c2_exp``.

        Returns
        -------
        tuple
            The ``c2_exp`` shape, a ``(count, element_shape)`` pair for
            sequences, or ``("unknown",)`` when it cannot be determined.
        """
        try:
            c2_exp = data.get("c2_exp", [])
            if hasattr(c2_exp, "shape"):
                return c2_exp.shape  # type: ignore[no-any-return]
            if isinstance(c2_exp, (list, tuple)) and len(c2_exp) > 0:
                return (len(c2_exp), getattr(c2_exp[0], "shape", "unknown"))
            return ("unknown",)
        except (AttributeError, TypeError, IndexError):
            return ("unknown",)

    @log_performance(threshold=0.05)
    def _validate_raw_data(
        self,
        data: dict[str, Any],
        result: QualityControlResult,
    ) -> None:
        """Validate raw data integrity and basic format via :func:`validate_xpcs_data`.

        Parameters
        ----------
        data : dict
            Raw data dictionary.
        result : QualityControlResult
            Result accumulator updated in place.
        """
        logger.debug("Validating raw data stage")

        validation_level = (
            "basic" if self.quality_config.validation_level in ["none", "basic"] else "full"
        )
        validation_report = validate_xpcs_data(data, self.config, validation_level)

        # Convert validation report to our format
        result.issues.extend(validation_report.errors)
        result.issues.extend(validation_report.warnings)
        result.issues.extend(validation_report.info)

        # Extract metrics from validation report
        if validation_report.data_statistics:
            self._extract_metrics_from_validation(validation_report, result.metrics)

        logger.debug(
            f"Raw data validation completed: {len(result.issues)} issues found",
        )

    def _validate_filtered_data(
        self,
        data: dict[str, Any],
        result: QualityControlResult,
        previous_result: QualityControlResult | None,
    ) -> None:
        """Validate that filtering retained enough data without corrupting it.

        Computes a data-retention efficiency against the previous stage and runs
        basic quality checks.

        Parameters
        ----------
        data : dict
            Filtered data dictionary.
        result : QualityControlResult
            Result accumulator updated in place.
        previous_result : QualityControlResult or None
            Previous-stage result providing the pre-filter shape baseline.
        """
        logger.debug("Validating filtered data stage")

        # Retention = post-filter matrix count vs the GENUINE pre-filter count
        # supplied by the loader. The previous-stage shape is NOT a valid
        # baseline: the loader filters `data` before either QC stage runs, so
        # both stages see the same already-filtered array (retention ~100%).
        baseline_count = self._prefilter_matrix_count
        current_shape = self._get_data_shape(data)
        current_size: int | None = None
        if isinstance(current_shape, tuple) and current_shape and isinstance(current_shape[0], int):
            current_size = current_shape[0]

        if baseline_count and baseline_count > 0 and current_size is not None:
            try:
                retention_fraction = current_size / baseline_count
                result.metrics.filtering_efficiency = retention_fraction * 100

                if retention_fraction < 0.1:  # Less than 10% data retained
                    result.issues.append(
                        ValidationIssue(
                            severity="warning",
                            category="data_quality",
                            message=f"Filtering removed {(1 - retention_fraction) * 100:.1f}% of data",
                            recommendation="Check filtering criteria - may be too restrictive",
                        ),
                    )
                elif retention_fraction > 0.95:  # More than 95% retained
                    result.issues.append(
                        ValidationIssue(
                            severity="info",
                            category="data_quality",
                            message=f"Filtering retained {retention_fraction * 100:.1f}% of data",
                            recommendation="Filtering may not be necessary with current settings",
                        ),
                    )
            except (AttributeError, TypeError, IndexError):
                logger.warning(
                    "Could not compare data sizes before/after filtering",
                )
        else:
            # No genuine pre-filter baseline (e.g. a cache hit): retention is
            # unmeasurable here, so report no measurable loss and emit no
            # (misleading) retention recommendation.
            result.metrics.filtering_efficiency = 100.0

        # Validate filtered data quality
        self._basic_data_quality_checks(data, result)

        logger.debug(
            f"Filtered data validation completed: filtering_efficiency={result.metrics.filtering_efficiency:.1f}%",
        )

    def _validate_preprocessed_data(
        self,
        data: dict[str, Any],
        result: QualityControlResult,
        previous_result: QualityControlResult | None,
    ) -> None:
        """Validate that preprocessing preserved physics and quality.

        Checks for processing artifacts and, when a baseline is available,
        computes a transformation-fidelity score (skipping the gate when no
        usable baseline exists).

        Parameters
        ----------
        data : dict
            Preprocessed data dictionary.
        result : QualityControlResult
            Result accumulator updated in place.
        previous_result : QualityControlResult or None
            Previous-stage result used as the fidelity baseline.
        """
        logger.debug("Validating preprocessed data stage")

        # Check that preprocessing didn't introduce artifacts
        c2_exp = data.get("c2_exp", [])
        if hasattr(c2_exp, "shape") or isinstance(c2_exp, (list, tuple)):
            # Check for processing artifacts
            result.metrics.preprocessing_success = self._check_preprocessing_artifacts(
                c2_exp,
            )

            if not result.metrics.preprocessing_success:
                result.issues.append(
                    ValidationIssue(
                        severity="error",
                        category="preprocessing",
                        message="Preprocessing introduced artifacts or corrupted data",
                        recommendation="Review preprocessing settings and validate input data",
                    ),
                )

        # Compare with previous stage if available
        if previous_result:
            fidelity = self._compute_transformation_fidelity(data, previous_result)

            if fidelity is None:
                # No usable baseline — skip the gate rather than compare against
                # a fabricated value (M-3).
                logger.info("No usable transformation-fidelity baseline; skipping fidelity check.")
            else:
                result.metrics.transformation_fidelity = fidelity
                if fidelity < 0.8:  # Less than 80% fidelity
                    result.issues.append(
                        ValidationIssue(
                            severity="warning",
                            category="preprocessing",
                            message=f"Preprocessing fidelity low: {fidelity:.2f}",
                            recommendation="Check preprocessing parameters for excessive modification",
                        ),
                    )

        # Basic + advanced quality checks. Without the basic pass here,
        # correlation_validity/signal_to_noise stay at their 0.0 default and
        # PREPROCESSED_DATA can never reach pass_threshold even for good data.
        self._basic_data_quality_checks(data, result)
        self._advanced_data_quality_checks(data, result)

        logger.debug(
            f"Preprocessed data validation completed: fidelity={result.metrics.transformation_fidelity:.2f}",
        )

    def _validate_final_data(
        self,
        data: dict[str, Any],
        result: QualityControlResult,
        previous_result: QualityControlResult | None,
    ) -> None:
        """Run comprehensive validation for analysis-ready data.

        Combines a full quality assessment, optional physics validation, and an
        analysis-readiness score.

        Parameters
        ----------
        data : dict
            Final data dictionary.
        result : QualityControlResult
            Result accumulator updated in place.
        previous_result : QualityControlResult or None
            Previous-stage result (currently unused at this stage).
        """
        logger.debug("Validating final data stage")

        # Comprehensive data quality assessment
        self._comprehensive_quality_assessment(data, result)

        # Physics validation if enabled
        validation_level = self.quality_config.validation_level
        if validation_level in ["standard", "comprehensive"]:
            validation_report = validate_xpcs_data(data, self.config, "full")

            # Merge validation results
            result.issues.extend(
                [
                    issue
                    for issue in validation_report.errors + validation_report.warnings
                    if not any(existing.message == issue.message for existing in result.issues)
                ],
            )

            # Update metrics with physics validation
            if validation_report.physics_checks:
                result.metrics.q_range_validity = (
                    100.0 if validation_report.physics_checks.get("q_range_valid", False) else 50.0
                )

        # Analysis readiness check
        readiness_score = self._assess_analysis_readiness(data, result)
        result.metrics.overall_score = max(
            result.metrics.overall_score,
            readiness_score,
        )

        logger.debug(
            f"Final data validation completed: readiness_score={readiness_score:.1f}",
        )

    def _basic_data_quality_checks(
        self,
        data: dict[str, Any],
        result: QualityControlResult,
    ) -> None:
        """Run basic correlation-matrix quality checks.

        Scores correlation validity from the mean value and estimates the
        signal-to-noise ratio, updating ``result.metrics``.

        Parameters
        ----------
        data : dict
            Data dictionary containing ``c2_exp``.
        result : QualityControlResult
            Result accumulator updated in place.
        """
        c2_exp = data.get("c2_exp", [])

        if hasattr(c2_exp, "shape") or isinstance(c2_exp, (list, tuple)):
            try:
                arr = np.asarray(c2_exp)

                # Check correlation validity
                if arr.size > 0:
                    # Populate finite_fraction here too (not just in
                    # _basic_raw_data_validation) so stages that only call this
                    # helper (FILTERED_DATA, PREPROCESSED_DATA) leave a real
                    # baseline for _compute_transformation_fidelity's ratio,
                    # instead of the 0.0 default that floors its denominator.
                    result.metrics.finite_fraction = max(
                        result.metrics.finite_fraction,
                        float(np.sum(np.isfinite(arr)) / arr.size),
                    )

                    # Check for reasonable correlation values
                    mean_val = np.nanmean(arr)
                    if 0.5 <= mean_val <= 3.0:
                        result.metrics.correlation_validity = 85.0
                    elif 0.1 <= mean_val <= 5.0:
                        result.metrics.correlation_validity = 60.0
                    else:
                        result.metrics.correlation_validity = 30.0
                        result.issues.append(
                            ValidationIssue(
                                severity="warning",
                                category="data_quality",
                                message=f"Unusual correlation values: mean={mean_val:.3f}",
                                recommendation="Check data normalization and calibration",
                            ),
                        )

                    # Signal-to-noise estimation
                    std_val = np.nanstd(arr)
                    if mean_val > 0:
                        snr = mean_val / std_val if std_val > 0 else 100.0
                        result.metrics.signal_to_noise = min(
                            snr * 10,
                            100.0,
                        )  # Scale to 0-100
            except (AttributeError, TypeError, IndexError):
                logger.warning("Could not perform basic data quality checks")

    def _advanced_data_quality_checks(
        self,
        data: dict[str, Any],
        result: QualityControlResult,
    ) -> None:
        """Run advanced quality checks (matrix symmetry and decay).

        Parameters
        ----------
        data : dict
            Data dictionary containing ``c2_exp``.
        result : QualityControlResult
            Result accumulator updated in place.
        """
        c2_exp = data.get("c2_exp", [])

        try:
            # hasattr(shape): JAX arrays are not np.ndarray but must be checked too.
            is_array_like = hasattr(c2_exp, "shape") or isinstance(c2_exp, (list, tuple))
            if is_array_like and len(c2_exp) > 0:
                c2_exp_arr = np.asarray(c2_exp)
                # A bare 2-D c2_exp is a single (N, N) correlation matrix, not a
                # stack — iterating it directly yields 1-D rows and silently
                # skips every symmetry/decay check below. Wrap it as a
                # one-matrix list instead of iterating.
                matrices = (
                    [c2_exp_arr]
                    if c2_exp_arr.ndim == 2
                    else [np.asarray(matrix) for matrix in c2_exp]
                )

                # Symmetry analysis for correlation matrices
                symmetry_scores = []
                for matrix in matrices:
                    if matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]:
                        symmetry_error = np.nanmean(np.abs(matrix - matrix.T))
                        max_val = np.nanmax(np.abs(matrix))
                        if max_val > 0:
                            symmetry_score = max(
                                0,
                                100 * (1 - symmetry_error / max_val),
                            )
                            symmetry_scores.append(symmetry_score)

                if symmetry_scores:
                    result.metrics.symmetry_score = np.mean(symmetry_scores)

                    if result.metrics.symmetry_score < 80:
                        result.issues.append(
                            ValidationIssue(
                                severity="warning",
                                category="data_quality",
                                message=f"Poor matrix symmetry: {result.metrics.symmetry_score:.1f}%",
                                recommendation="Check correlation matrix reconstruction",
                            ),
                        )

                # Correlation decay analysis
                decay_rates = []
                for matrix in matrices:
                    if matrix.ndim == 2:
                        # offset=1 (lag-1), not the main diagonal (offset=0): the
                        # main diagonal is the tau=0 self-correlation/shot-noise
                        # spike, not a physically meaningful g2 baseline. Mirrors
                        # filtering_utils.py's near_zero_lag_correlation fix.
                        diag = np.diagonal(matrix, offset=1)
                        if len(diag) > 10 and diag[0] > 0:
                            decay_rate = (diag[0] - diag[min(10, len(diag) - 1)]) / diag[0]
                            if 0 <= decay_rate <= 1:
                                decay_rates.append(decay_rate)

                if decay_rates:
                    result.metrics.correlation_decay = np.mean(decay_rates) * 100
        except (AttributeError, TypeError, IndexError):
            logger.warning("Could not perform advanced data quality checks")

    def _comprehensive_quality_assessment(
        self,
        data: dict[str, Any],
        result: QualityControlResult,
    ) -> None:
        """Run the combined quality assessment for final data.

        Aggregates basic and advanced checks plus completeness and consistency
        checks.

        Parameters
        ----------
        data : dict
            Final data dictionary.
        result : QualityControlResult
            Result accumulator updated in place.
        """
        # Combine all previous checks
        self._basic_data_quality_checks(data, result)
        self._advanced_data_quality_checks(data, result)

        # Additional comprehensive checks
        try:
            # Data completeness check
            required_keys = [
                "wavevector_q_list",
                "phi_angles_list",
                "t1",
                "t2",
                "c2_exp",
            ]
            completeness = sum(1 for key in required_keys if key in data) / len(required_keys) * 100

            if completeness < 100:
                result.issues.append(
                    ValidationIssue(
                        severity="error",
                        category="completeness",
                        message=f"Data completeness: {completeness:.0f}%",
                        recommendation="Ensure all required data components are present",
                    ),
                )

            # Consistency checks
            self._check_data_consistency(data, result)

        except Exception as e:
            logger.warning(f"Comprehensive quality assessment failed: {e}")

    def _check_data_consistency(
        self,
        data: dict[str, Any],
        result: QualityControlResult,
    ) -> None:
        """Check shape consistency across ``c2_exp``, ``t1``, and ``t2``.

        Parameters
        ----------
        data : dict
            Data dictionary to check.
        result : QualityControlResult
            Result accumulator updated in place (sets ``time_consistency``).
        """
        try:
            c2_exp = data.get("c2_exp", [])
            t1 = data.get("t1", [])
            t2 = data.get("t2", [])

            if hasattr(c2_exp, "shape") and hasattr(t1, "shape") and hasattr(t2, "shape"):
                c2_shape = c2_exp.shape
                t1_shape = t1.shape
                t2_shape = t2.shape

                # Check time-correlation consistency
                if len(c2_shape) >= 2:
                    matrix_size = c2_shape[-1]
                    if len(t1_shape) > 0 and t1_shape[-1] != matrix_size:
                        result.issues.append(
                            ValidationIssue(
                                severity="warning",
                                category="consistency",
                                message=f"Time array size {t1_shape[-1]} doesn't match matrix size {matrix_size}",
                                recommendation="Check time array generation",
                            ),
                        )

                result.metrics.time_consistency = (
                    len(t1_shape) > 0
                    and t1_shape == t2_shape
                    and (len(c2_shape) == 0 or t1_shape[-1] == c2_shape[-1])
                )
        except (AttributeError, TypeError, IndexError):
            # The dataclass default (time_consistency=True) must NOT stand in
            # for a check that couldn't run -- that would score a genuinely
            # broken/mismatched time axis as fully consistent.
            result.metrics.time_consistency = False
            logger.warning("Could not perform data consistency checks")

    def _check_preprocessing_artifacts(self, c2_exp: Any) -> bool:
        """Check correlation data for preprocessing artifacts.

        Parameters
        ----------
        c2_exp : Any
            Correlation data to inspect.

        Returns
        -------
        bool
            ``True`` if the data is finite and within a realistic value range,
            ``False`` otherwise.
        """
        try:
            arr = np.asarray(c2_exp)

            # Check for NaN/Inf introduction
            if not np.all(np.isfinite(arr)):
                return False

            # Check for unrealistic value ranges
            if arr.size > 0:
                min_val, max_val = np.nanmin(arr), np.nanmax(arr)
                if min_val < -10 or max_val > 100:  # Unrealistic correlation values
                    return False

            return True
        except (AttributeError, TypeError, IndexError, ValueError):
            return False

    def _compute_transformation_fidelity(
        self,
        current_data: dict[str, Any],
        previous_result: QualityControlResult,
    ) -> float | None:
        """Compute the fidelity of a data transformation.

        Parameters
        ----------
        current_data : dict
            Post-transformation data dictionary.
        previous_result : QualityControlResult
            Previous-stage result providing the finite-fraction baseline.

        Returns
        -------
        float or None
            A fidelity ratio in ``[0.0, 1.0]``, or ``None`` when no usable
            baseline is available.

        Notes
        -----
        Returns ``None`` when no usable baseline is available (M-3). Previously
        this returned a fabricated 0.8 — exactly the downstream threshold — so
        the fidelity gate passed trivially on first run / cache miss. ``None``
        lets the caller skip the gate rather than compare against a made-up value.
        """
        try:
            # Simple fidelity measure based on data statistics preservation
            current_c2 = current_data.get("c2_exp", [])
            if hasattr(current_c2, "shape") and hasattr(current_c2, "size"):
                current_arr = np.asarray(current_c2)

                # Use previous quality score as baseline
                if previous_result.metrics.overall_score > 0:
                    # Higher fidelity if current quality is maintained
                    current_finite_fraction = (
                        np.sum(np.isfinite(current_arr)) / current_arr.size
                        if current_arr.size > 0
                        else 0.0
                    )

                    # Simple fidelity measure
                    return min(
                        1.0,
                        current_finite_fraction / max(0.1, previous_result.metrics.finite_fraction),
                    )

            return None  # No usable baseline — caller skips the fidelity gate
        except (AttributeError, TypeError, IndexError):
            return None  # Could not compute fidelity — skip the gate, don't fake it

    def _assess_analysis_readiness(
        self,
        data: dict[str, Any],
        result: QualityControlResult,
    ) -> float:
        """Assess overall analysis readiness as a weighted score.

        Combines completeness, data quality, physics validity, and processing
        success with fixed weights.

        Parameters
        ----------
        data : dict
            Data dictionary to assess.
        result : QualityControlResult
            Result whose metrics feed the score.

        Returns
        -------
        float
            Readiness score on a 0-100 scale.
        """
        readiness_factors = []

        # Data completeness (weight: 0.3)
        required_keys = ["wavevector_q_list", "phi_angles_list", "t1", "t2", "c2_exp"]
        completeness = sum(1 for key in required_keys if key in data) / len(
            required_keys,
        )
        readiness_factors.append((completeness * 100, 0.3))

        # Data quality (weight: 0.4)
        quality_score = (
            result.metrics.finite_fraction * 100
            + result.metrics.correlation_validity
            + result.metrics.signal_to_noise
        ) / 3
        readiness_factors.append((quality_score, 0.4))

        # Physics validity (weight: 0.2)
        physics_score = (
            result.metrics.q_range_validity + (100 if result.metrics.time_consistency else 0)
        ) / 2
        readiness_factors.append((physics_score, 0.2))

        # Processing success (weight: 0.1)
        processing_score = (
            (100 if result.metrics.preprocessing_success else 0)
            + result.metrics.filtering_efficiency
        ) / 2
        readiness_factors.append((processing_score, 0.1))

        # Weighted average
        total_score = sum(score * weight for score, weight in readiness_factors)
        total_weight = sum(weight for _, weight in readiness_factors)

        return total_score / total_weight if total_weight > 0 else 0.0

    @log_performance(threshold=0.1)
    def _apply_auto_repair(
        self,
        data: dict[str, Any],
        result: QualityControlResult,
    ) -> bool:
        """Apply automatic data repairs based on detected issues and config.

        Conservative mode repairs NaN/infinite values; negative-correlation and
        scaling repairs run only in aggressive mode.

        Parameters
        ----------
        data : dict
            Data dictionary, mutated in place by the enabled repairs.
        result : QualityControlResult
            Result whose repair metrics are updated.

        Returns
        -------
        bool
            ``True`` if any repair modified the data.
        """
        if self.quality_config.auto_repair == "disabled":
            return False

        logger.info(
            f"Applying auto-repair with strategy: {self.quality_config.auto_repair}",
        )
        data_modified = False
        repairs_applied: list[str] = []

        try:
            # Repair NaN values
            if self.quality_config.repair_nan_values:
                modified = self._repair_nan_values(data, repairs_applied)
                data_modified = data_modified or modified

            # Repair infinite values
            if self.quality_config.repair_infinite_values:
                modified = self._repair_infinite_values(data, repairs_applied)
                data_modified = data_modified or modified

            # Repair negative correlations (conservative)
            if (
                self.quality_config.repair_negative_correlations
                and self.quality_config.auto_repair == "aggressive"
            ):
                modified = self._repair_negative_correlations(data, repairs_applied)
                data_modified = data_modified or modified

            # Update repair metrics
            result.repairs_applied = repairs_applied
            result.metrics.issues_detected = len(
                [issue for issue in result.issues if issue.severity in ["error", "warning"]],
            )
            result.metrics.issues_repaired = len(repairs_applied)

            if result.metrics.issues_detected > 0:
                result.metrics.repair_success_rate = (
                    result.metrics.issues_repaired / result.metrics.issues_detected * 100
                )

            if repairs_applied:
                logger.info(
                    f"Auto-repair completed: {len(repairs_applied)} repairs applied",
                )

        except Exception as e:
            logger.error(f"Auto-repair failed: {e}")

        return data_modified

    def _repair_nan_values(
        self,
        data: dict[str, Any],
        repairs_applied: list[str],
    ) -> bool:
        """Replace NaN/non-finite values with per-array median estimates.

        Correlation matrices are repaired matrix-by-matrix; other arrays use a
        global finite median.

        Parameters
        ----------
        data : dict
            Data dictionary, mutated in place.
        repairs_applied : list of str
            Accumulator appended with a description of each repair.

        Returns
        -------
        bool
            ``True`` if any value was replaced.
        """
        data_modified = False

        for key, value in data.items():
            if key == "wavevector_q_list":
                # NaN here is legitimate bad-pixel masking (one entry per
                # (q, phi) pair); fabricating a median would assign a fake q
                # to an intentionally-excluded pixel. inf is still repaired
                # by _repair_infinite_values.
                continue
            if hasattr(value, "shape") or isinstance(value, (list, tuple, np.ndarray)):
                try:
                    is_jax_input = _is_jax_array(value)
                    arr = np.asarray(value)
                    nan_mask = ~np.isfinite(arr)
                    # Track repair per key — a cumulative flag would falsely
                    # attribute a "Repaired NaN values in {key}" message to later
                    # keys once any earlier key had been repaired.
                    key_modified = False

                    if np.any(nan_mask):
                        # np.asarray(jax_array) is a read-only view; copy only now.
                        arr = _writable(arr)
                        if key == "c2_exp" and arr.ndim >= 2:
                            # For correlation matrices, interpolate from neighbors.
                            # ndim==2 is a single matrix (repair once); ndim>2 is a
                            # stack of matrices (repair each). Iterating range(len(arr))
                            # for ndim==2 would re-scan the whole matrix n_rows times.
                            matrices = arr if arr.ndim > 2 else (arr,)
                            for matrix in matrices:
                                if np.any(~np.isfinite(matrix)):
                                    # Simple interpolation from finite neighbors
                                    finite_values = matrix[np.isfinite(matrix)]
                                    if len(finite_values) > 0:
                                        replacement_value = np.median(finite_values)
                                        matrix[~np.isfinite(matrix)] = replacement_value
                                        key_modified = True
                            # Write repaired array back; np.asarray() of a list/JAX
                            # array creates a detached copy, so the loop above mutated
                            # `arr` only — we must propagate it back to `data`.
                            if key_modified:
                                data[key] = jnp.asarray(arr) if is_jax_input else arr
                        else:
                            # For other arrays, use median replacement
                            finite_values = arr[np.isfinite(arr)]
                            if len(finite_values) > 0:
                                replacement_value = np.median(finite_values)
                                arr[nan_mask] = replacement_value
                                data[key] = jnp.asarray(arr) if is_jax_input else arr
                                key_modified = True

                        if key_modified:
                            data_modified = True
                            n_repaired = int(np.sum(nan_mask))
                            repairs_applied.append(f"Repaired NaN values in {key}")
                            # A3: median-fill fabricates values indistinguishable
                            # from measured data once it reaches the fit - this
                            # must be loud (WARNING), not buried at INFO/DEBUG.
                            logger.warning(
                                f"repair_nan_values replaced {n_repaired} non-finite "
                                f"value(s) in '{key}' with the per-array/matrix median"
                            )
                except (AttributeError, TypeError, IndexError, ValueError) as e:
                    logger.debug(f"Could not repair NaN values in {key}: {e}")

        return data_modified

    def _repair_infinite_values(
        self,
        data: dict[str, Any],
        repairs_applied: list[str],
    ) -> bool:
        """Clip infinite values to the finite min/max of each array.

        Parameters
        ----------
        data : dict
            Data dictionary, mutated in place.
        repairs_applied : list of str
            Accumulator appended with a description of each repair.

        Returns
        -------
        bool
            ``True`` if any value was replaced.
        """
        data_modified = False

        for key, value in data.items():
            if hasattr(value, "shape") or isinstance(value, (list, tuple, np.ndarray)):
                try:
                    is_jax_input = _is_jax_array(value)
                    arr = np.asarray(value)
                    inf_mask = np.isinf(arr)

                    if np.any(inf_mask):
                        finite_values = arr[np.isfinite(arr)]
                        if len(finite_values) > 0:
                            arr = _writable(arr)  # read-only for JAX input
                            # Replace with max/min of finite values
                            pos_inf_mask = np.isposinf(arr)
                            neg_inf_mask = np.isneginf(arr)

                            if np.any(pos_inf_mask):
                                arr[pos_inf_mask] = np.max(finite_values)
                            if np.any(neg_inf_mask):
                                arr[neg_inf_mask] = np.min(finite_values)

                            data[key] = jnp.asarray(arr) if is_jax_input else arr
                            data_modified = True
                            repairs_applied.append(f"Repaired infinite values in {key}")
                            logger.warning(
                                f"repair_infinite_values replaced {int(np.sum(inf_mask))} "
                                f"infinite value(s) in '{key}' with the finite max/min"
                            )
                except (AttributeError, TypeError, IndexError, ValueError) as e:
                    logger.debug(f"Could not repair infinite values in {key}: {e}")

        return data_modified

    def _repair_negative_correlations(
        self,
        data: dict[str, Any],
        repairs_applied: list[str],
    ) -> bool:
        """Clamp negative correlation values to a small positive floor.

        Aggressive mode only.

        Parameters
        ----------
        data : dict
            Data dictionary, mutated in place.
        repairs_applied : list of str
            Accumulator appended with a description of each repair.

        Returns
        -------
        bool
            ``True`` if any value was clamped.
        """
        data_modified = False

        c2_exp = data.get("c2_exp")
        if c2_exp is not None:
            try:
                is_jax_input = _is_jax_array(c2_exp)
                arr = np.asarray(c2_exp)
                negative_mask = arr < 0
                normalized_mask = data.get("_normalized_mask")

                # Finding #6 (2026-07-23): a matrix that was genuinely
                # normalized (STATISTICAL/ROBUST actually ran, not skipped
                # for near-zero variance/IQR) legitimately holds negative
                # values by design -- don't clamp those. Matrices with no
                # tracked mask (no preprocessing, or a non-normalizing
                # method) keep today's behavior: clamp unconditionally.
                if normalized_mask is not None and arr.ndim >= 1:
                    skip_repair = np.zeros_like(negative_mask, dtype=bool)
                    n_marked = min(len(normalized_mask), arr.shape[0])
                    for i in range(n_marked):
                        if normalized_mask[i]:
                            skip_repair[i] = True
                    effective_mask = negative_mask & ~skip_repair
                else:
                    effective_mask = negative_mask

                if np.any(effective_mask):
                    # An integer-dtype c2_exp truncates the 1e-6 floor to exactly
                    # 0 on assignment (mirrors the guard in preprocessing.py's
                    # _correct_diagonal_enhanced / _normalize_data / _reduce_noise).
                    if not np.issubdtype(arr.dtype, np.floating):
                        arr = arr.astype(np.float64)
                    arr = _writable(arr)  # read-only for JAX input
                    arr[effective_mask] = 1e-6
                    data["c2_exp"] = jnp.asarray(arr) if is_jax_input else arr
                    data_modified = True
                    if normalized_mask is not None:
                        n_skipped_matrices = int(np.sum(normalized_mask[:n_marked]))
                        repairs_applied.append(
                            f"Repaired negative correlation values "
                            f"({n_skipped_matrices} normalized matrix/matrices exempted)"
                        )
                    else:
                        repairs_applied.append("Repaired negative correlation values")
            except (AttributeError, TypeError, IndexError, ValueError) as e:
                logger.debug(f"Could not repair negative correlation values: {e}")

        return data_modified

    def _revalidate_after_repair(
        self,
        data: dict[str, Any],
        result: QualityControlResult,
    ) -> None:
        """Re-run quality checks and drop issues addressed by repairs.

        Parameters
        ----------
        data : dict
            Repaired data dictionary.
        result : QualityControlResult
            Result whose metrics and issue list are updated in place.
        """
        logger.debug("Re-validating data after auto-repair")

        # The re-check re-emits its own issues; drop the earlier copies first so
        # they are neither doubled (extra score penalty) nor left stale.
        result.issues = [
            i for i in result.issues if not i.message.startswith(_BASIC_CHECK_ISSUE_PREFIXES)
        ]

        # Update metrics after repair
        self._basic_data_quality_checks(data, result)

        # Remove issues that were fixed
        remaining_issues = []
        for issue in result.issues:
            if not self._issue_was_repaired(issue, result.repairs_applied):
                remaining_issues.append(issue)

        result.issues = remaining_issues

    def _issue_was_repaired(
        self,
        issue: ValidationIssue,
        repairs_applied: list[str],
    ) -> bool:
        """Return whether a repair likely addressed an issue.

        Matches issue messages to applied repairs via shared keywords.

        Parameters
        ----------
        issue : ValidationIssue
            Issue to test.
        repairs_applied : list of str
            Descriptions of applied repairs.

        Returns
        -------
        bool
            ``True`` if the issue appears to have been repaired.
        """
        issue_keywords = {
            "non-finite": ["NaN", "infinite", "non-finite"],
            "negative": ["negative"],
            "scaling": ["rescaling", "scaling"],
        }

        for repair in repairs_applied:
            for keywords in issue_keywords.values():
                if any(keyword.lower() in repair.lower() for keyword in keywords):
                    if any(keyword.lower() in issue.message.lower() for keyword in keywords):
                        return True

        return False

    def _compute_overall_quality_score(self, result: QualityControlResult) -> float:
        """Compute the overall quality score from weighted metrics.

        Applies per-issue penalties and a repair-success bonus, clamped to
        ``[0, 100]``.

        Parameters
        ----------
        result : QualityControlResult
            Result whose metrics and issues drive the score.

        Returns
        -------
        float
            Overall quality score on a 0-100 scale.
        """
        # Weighted scoring system
        score_components = [
            (result.metrics.finite_fraction * 100, 0.2),  # Data integrity
            (result.metrics.correlation_validity, 0.25),  # Correlation validity
            (min(result.metrics.signal_to_noise, 100), 0.2),  # Signal quality
            (result.metrics.symmetry_score, 0.15),  # Matrix symmetry
            (result.metrics.q_range_validity, 0.1),  # Physics validity
            (100 if result.metrics.time_consistency else 50, 0.1),  # Time consistency
        ]

        # Apply issue penalties
        error_penalty = len([issue for issue in result.issues if issue.severity == "error"]) * 10
        warning_penalty = len([issue for issue in result.issues if issue.severity == "warning"]) * 5

        # Weighted score
        weighted_score = sum(score * weight for score, weight in score_components)
        total_weight = sum(weight for _, weight in score_components)
        base_score = weighted_score / total_weight if total_weight > 0 else 0

        # Apply penalties and repair bonus
        final_score = base_score - error_penalty - warning_penalty

        # Bonus for successful repairs
        if result.metrics.repair_success_rate > 0:
            repair_bonus = result.metrics.repair_success_rate * 0.1
            final_score += repair_bonus

        return max(0.0, min(100.0, final_score))

    def _generate_recommendations(self, result: QualityControlResult) -> list[str]:
        """Generate actionable recommendations from a stage result.

        Parameters
        ----------
        result : QualityControlResult
            Result to derive recommendations from.

        Returns
        -------
        list of str
            Human-readable recommendation strings.
        """
        recommendations = []

        # Score-based recommendations
        if result.metrics.overall_score < self.quality_config.pass_threshold:
            recommendations.append(
                "Data quality below acceptable threshold - review preprocessing settings",
            )

        if result.metrics.finite_fraction < 0.95:
            recommendations.append(
                "Consider additional data cleaning to remove non-finite values",
            )

        if result.metrics.correlation_validity < 70:
            recommendations.append(
                "Check correlation calculation and normalization procedures",
            )

        if result.metrics.signal_to_noise < 30:
            recommendations.append(
                "Consider noise reduction preprocessing or longer acquisition times",
            )

        if result.metrics.symmetry_score < 80:
            recommendations.append("Review correlation matrix reconstruction method")

        if result.metrics.filtering_efficiency < 50:
            recommendations.append("Filtering may be too restrictive - review criteria")

        if result.metrics.filtering_efficiency > 95:
            recommendations.append(
                "Filtering criteria may be too permissive - consider tightening",
            )

        # Stage-specific recommendations
        if result.stage == QualityControlStage.FINAL_DATA:
            if result.metrics.overall_score >= self.quality_config.excellent_threshold:
                recommendations.append("Excellent data quality - ready for analysis")
            elif result.metrics.overall_score >= self.quality_config.warn_threshold:
                recommendations.append("Good data quality - proceed with analysis")
            elif result.metrics.overall_score >= self.quality_config.pass_threshold:
                recommendations.append(
                    "Acceptable data quality - consider additional preprocessing",
                )

        return recommendations

    def _cache_key(
        self,
        data: dict[str, Any],
        stage: QualityControlStage,
        previous_result: QualityControlResult | None,
    ) -> str:
        """Return the cache key for one validation call.

        The result depends on more than ``c2_exp``: the other fields (a missing
        ``t2`` fails validation), the loader-supplied pre-filter matrix count
        (FILTERED_DATA retention) and the previous-stage result (PREPROCESSED_DATA
        fidelity reads its score and finite fraction). All of them are in the key,
        so only an identical input in an identical context is a cache hit.
        """
        digest = hashlib.sha256()
        for name in sorted(data, key=str):
            value = data[name]
            digest.update(str(name).encode())
            try:
                arr = np.asarray(value)
                if arr.dtype == object:
                    raise TypeError
                digest.update(f"{arr.dtype.str}{arr.shape}".encode())
                # uint8 view: hashlib reads the buffer without the .tobytes() copy.
                digest.update(np.ascontiguousarray(arr).reshape(-1).view(np.uint8))
            except (AttributeError, TypeError, ValueError):
                digest.update(repr(value)[:200].encode())
        context: list[Any] = [self._prefilter_matrix_count]
        if previous_result is not None:
            context += [
                previous_result.stage.value,
                previous_result.metrics.overall_score,
                previous_result.metrics.finite_fraction,
            ]
        return f"{stage.value}_{digest.hexdigest()[:24]}_{context!r}"

    def _check_incremental_cache(
        self, data: dict[str, Any], cache_key: str
    ) -> QualityControlResult | None:
        """Return the cached result for ``cache_key`` when its data shape still matches.

        Parameters
        ----------
        data : dict
            Data dictionary (its shape is re-checked against the cached result).
        cache_key : str
            Key from :meth:`_cache_key`.

        Returns
        -------
        QualityControlResult or None
            A still-valid cached result, or ``None`` on a miss.
        """
        cached_result = self._validation_cache.get(cache_key)
        if cached_result is not None and cached_result.data_shape_before == self._get_data_shape(
            data
        ):
            return cached_result
        return None

    def _cache_result(self, cache_key: str, result: QualityControlResult) -> None:
        """Store a validation result for future incremental reuse.

        Evicts the oldest entries once the cache exceeds its size cap.

        Parameters
        ----------
        cache_key : str
            Key from :meth:`_cache_key`, computed before any auto-repair.
        result : QualityControlResult
            Result to cache.
        """
        self._validation_cache[cache_key] = result
        # Limit cache size
        if len(self._validation_cache) > 100:
            # Remove oldest entries
            keys_to_remove = list(self._validation_cache.keys())[:20]
            for key in keys_to_remove:
                del self._validation_cache[key]

    def _extract_metrics_from_validation(
        self,
        validation_report: Any,
        metrics: QualityMetrics,
    ) -> None:
        """Merge metrics from an external validation report into ``metrics``.

        Parameters
        ----------
        validation_report : Any
            Report from the validation subsystem.
        metrics : QualityMetrics
            Metrics object updated in place (finite fraction, overall score).
        """
        if hasattr(validation_report, "data_statistics"):
            stats = validation_report.data_statistics
            for stat in stats.values():
                if isinstance(stat, dict) and "finite_fraction" in stat:
                    metrics.finite_fraction = max(
                        metrics.finite_fraction,
                        stat["finite_fraction"],
                    )

        if hasattr(validation_report, "quality_score"):
            # Use existing quality score as baseline
            existing_score = validation_report.quality_score * 100  # Convert to 0-100 scale
            metrics.overall_score = max(metrics.overall_score, existing_score)

    @log_performance(threshold=0.05)
    def generate_quality_report(
        self,
        results: list[QualityControlResult],
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """Generate a comprehensive quality assessment report.

        Aggregates per-stage results into an overall summary, quality-evolution
        analysis, recommendations, and detailed metrics. The report is written
        to ``output_path`` only when both a path is given and detailed-report
        export is enabled in the config.

        Parameters
        ----------
        results : list of QualityControlResult
            Quality control results from all stages.
        output_path : str or None, optional
            Path to save the JSON report.

        Returns
        -------
        dict
            The comprehensive quality report.
        """
        logger.info("Generating comprehensive quality assessment report")

        report: dict[str, Any] = {
            "metadata": {
                "report_timestamp": time.time(),
                "report_version": "1.0.0",
                "quality_controller_config": {
                    "validation_level": self.quality_config.validation_level,
                    "auto_repair": self.quality_config.auto_repair,
                    "thresholds": {
                        "pass": self.quality_config.pass_threshold,
                        "warn": self.quality_config.warn_threshold,
                        "excellent": self.quality_config.excellent_threshold,
                    },
                },
            },
            "overall_summary": self._generate_overall_summary(results),
            "stage_results": {},
            "quality_evolution": self._analyze_quality_evolution(results),
            "recommendations": self._generate_final_recommendations(results),
            "detailed_metrics": {},
        }

        # Stage-specific results
        stage_results_dict: dict[str, Any] = {}
        for result in results:
            stage_name = result.stage.value
            stage_results_dict[stage_name] = {
                "summary": result.get_summary(),
                "metrics": result.metrics.to_dict(),
                "issues": [
                    {
                        "severity": issue.severity,
                        "category": issue.category,
                        "message": issue.message,
                        "recommendation": issue.recommendation,
                    }
                    for issue in result.issues
                ],
                "repairs_applied": result.repairs_applied,
                "recommendations": result.recommendations,
            }

            report["detailed_metrics"][stage_name] = result.metrics.to_dict()

        report["stage_results"] = stage_results_dict

        # Save report if path provided
        if output_path and self.quality_config.export_detailed_reports:
            try:
                # A bare filename (no directory component) makes dirname ""
                # and os.makedirs("") raises FileNotFoundError; only create
                # the parent when there is one.
                report_dir = os.path.dirname(output_path)
                if report_dir:
                    os.makedirs(report_dir, exist_ok=True)
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(report, f, indent=2, default=str)
                logger.info(f"Quality report saved to: {output_path}")
            except Exception as e:
                logger.error(f"Failed to save quality report: {e}")

        return report

    def _generate_overall_summary(
        self,
        results: list[QualityControlResult],
    ) -> dict[str, Any]:
        """Summarize quality across all stages.

        Parameters
        ----------
        results : list of QualityControlResult
            Per-stage results.

        Returns
        -------
        dict
            Overall status, final score, aggregate issue/repair counts, and
            pass/modify flags.
        """
        if not results:
            return {"status": "no_data", "overall_score": 0.0}

        final_result = results[-1] if results else None

        # Overall status determination
        if final_result:
            if final_result.metrics.overall_score >= self.quality_config.excellent_threshold:
                status = "excellent"
            elif final_result.metrics.overall_score >= self.quality_config.warn_threshold:
                status = "good"
            elif final_result.metrics.overall_score >= self.quality_config.pass_threshold:
                status = "acceptable"
            else:
                status = "poor"
        else:
            status = "unknown"

        # Aggregate statistics
        total_issues = sum(len(result.issues) for result in results)
        total_repairs = sum(len(result.repairs_applied) for result in results)
        avg_processing_time = np.mean([result.processing_time for result in results])

        return {
            "status": status,
            "overall_score": (final_result.metrics.overall_score if final_result else 0.0),
            "total_stages_processed": len(results),
            "total_issues_found": total_issues,
            "total_repairs_applied": total_repairs,
            "average_processing_time": avg_processing_time,
            "data_modified": any(result.data_modified for result in results),
            "all_stages_passed": all(result.passed for result in results),
        }

    def _analyze_quality_evolution(
        self,
        results: list[QualityControlResult],
    ) -> dict[str, Any]:
        """Analyze how quality evolved across the pipeline stages.

        Parameters
        ----------
        results : list of QualityControlResult
            Per-stage results in pipeline order.

        Returns
        -------
        dict
            Score progression, trend, improvement span, and per-stage
            bottlenecks; or an insufficient-data marker for fewer than two
            stages.
        """
        if len(results) < 2:
            return {"evolution": "insufficient_data"}

        scores = [result.metrics.overall_score for result in results]
        stages = [result.stage.value for result in results]

        evolution_analysis: dict[str, Any] = {
            "score_progression": dict(zip(stages, scores, strict=False)),
            "quality_trend": "improving" if scores[-1] > scores[0] else "declining",
            "max_improvement": max(scores) - min(scores),
            "final_vs_initial": scores[-1] - scores[0],
        }

        # Identify quality bottlenecks
        bottlenecks_list: list[dict[str, Any]] = []
        for _i, result in enumerate(results):
            if result.metrics.overall_score < self.quality_config.pass_threshold:
                bottlenecks_list.append(
                    {
                        "stage": result.stage.value,
                        "score": result.metrics.overall_score,
                        "main_issues": [issue.category for issue in result.issues[:3]],
                    },
                )

        evolution_analysis["bottlenecks"] = bottlenecks_list

        return evolution_analysis

    def _generate_final_recommendations(
        self,
        results: list[QualityControlResult],
    ) -> list[str]:
        """Generate overall recommendations from all stage results.

        Parameters
        ----------
        results : list of QualityControlResult
            Per-stage results.

        Returns
        -------
        list of str
            Human-readable recommendations spanning overall quality, applied
            repairs, and bottleneck stages.
        """
        recommendations = []

        if not results:
            return ["No quality control results available"]

        final_result = results[-1]

        # Overall quality recommendations
        if final_result.metrics.overall_score >= self.quality_config.excellent_threshold:
            recommendations.append(
                "Excellent data quality achieved - ready for analysis",
            )
        elif final_result.metrics.overall_score >= self.quality_config.warn_threshold:
            recommendations.append("Good data quality - proceed with confidence")
        elif final_result.metrics.overall_score >= self.quality_config.pass_threshold:
            recommendations.append(
                "Acceptable data quality - monitor results carefully",
            )
        else:
            recommendations.append(
                "Poor data quality - consider reprocessing or different parameters",
            )

        # Process improvement recommendations
        total_repairs = sum(len(result.repairs_applied) for result in results)
        if total_repairs > 0:
            recommendations.append(
                f"ℹ {total_repairs} automatic repairs were applied - review source data quality",
            )

        # Stage-specific recommendations
        bottleneck_stages = [
            result
            for result in results
            if result.metrics.overall_score < self.quality_config.pass_threshold
        ]
        if bottleneck_stages:
            stage_names = [result.stage.value for result in bottleneck_stages]
            recommendations.append(
                f"Quality issues in stages: {', '.join(stage_names)}",
            )

        return recommendations


# Quality control utility functions for easy integration
def create_quality_controller(config: dict[str, Any]) -> DataQualityController:
    """Create a :class:`DataQualityController` from a config dict.

    Parameters
    ----------
    config : dict
        Full configuration dictionary.

    Returns
    -------
    DataQualityController
        A configured controller instance.
    """
    return DataQualityController(config)


def validate_data_with_quality_control(
    data: dict[str, Any],
    config: dict[str, Any],
    stage: QualityControlStage = QualityControlStage.FINAL_DATA,
) -> QualityControlResult:
    """Validate data for a single stage with a fresh controller.

    Parameters
    ----------
    data : dict
        Data dictionary to validate.
    config : dict
        Full configuration dictionary.
    stage : QualityControlStage, optional
        Pipeline stage to validate (defaults to the final stage).

    Returns
    -------
    QualityControlResult
        The validation result for the requested stage.
    """
    controller = DataQualityController(config)
    return controller.validate_data_stage(data, stage)


# Export main classes and functions
__all__ = [
    "DataQualityController",
    "QualityControlStage",
    "QualityLevel",
    "RepairStrategy",
    "QualityMetrics",
    "QualityControlResult",
    "QualityControlConfig",
    "create_quality_controller",
    "validate_data_with_quality_control",
]
