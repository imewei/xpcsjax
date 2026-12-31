"""Mode-agnostic, scale-free fit-quality metric (NRMSE).

``reduced_chi_squared`` is not comparable across analysis modes: the homodyne
paths (``static_*`` / ``laminar_flow``) report ``sum((r / sigma)**2) / dof``,
where ``sigma`` is the data uncertainty when provided and a constant ``0.01``
placeholder otherwise (absolute scale, not relative), and ``dof`` counts the
full matrix except on the ``laminar_flow`` routes that zero some residuals and
leave those rows out (see ``OptimizationResult.reduced_chi_squared``); the
heterodyne path (``two_component``) reports the unweighted SSR over the
off-diagonal/t>0 mask divided by a far-lag noise-variance estimate. The same
``good`` / ``marginal`` / ``poor`` bands are applied to both, so the labels do
not mean the same thing.

This module computes ONE metric identically for every mode, from the final
parameters and the data only::

    nrmse = sqrt(SSR / n_valid) / std(c2_data over the same mask)

* the fitted surface comes from the plots' per-angle evaluator
  (``xpcsjax.viz.nlsq_plots._evaluate_c2_per_angle``), which evaluates the
  fit-time model for every mode, so no parameter layout is re-derived here;
* the mask excludes the ``t=0`` row/column and the main diagonal (the
  zero-lag self-correlation spike) for every mode, i.e. the heterodyne
  ``(n_t - 1) * (n_t - 2)`` support;
* the denominator is a DATA statistic (not a fitted contrast), so the optimizer
  cannot improve the metric by collapsing a parameter. It is POOLED over all
  angles, so between-angle offset/contrast spread inflates ``c2_std`` and
  NRMSE reads somewhat better than a per-angle RMS would; compare fits of the
  same dataset, not the absolute value across datasets.

``nrmse`` reads as "RMS misfit as a fraction of the data's own spread": 0.05 =
residuals are 5 % of the c2 dynamic range. It is advisory and does not drive
``quality_flag``. That follows ``reduced_chi_squared``, except that an unweighted fit that
explains nothing is ``"poor"``: ``results.flag_unexplained_fit`` judges it in the optimizer
against the spread about each angle's mean, so its ratio can be higher than this one. A fit
that lost its diffusion term is ``"poor"`` too, whatever its misfit. An unweighted ``"good"``
fit that leaves a structured misfit is ``"marginal"`` (``results.fit_has_structured_misfit``).

The block also carries ``noise_scale`` (see :mod:`xpcsjax.service.noise_scale`): the
per-angle far-lag MAD scatter of the data and of the fit residual. It is advisory
and descriptive, not the fit's ``sigma``, and nothing reads it back as an input. It
is computed under its own error boundary: a setup, import or assembly failure drops
the key; a failure computing one angle's series marks that series
``computation_failed``; a failure of the summary log line leaves the assembled block
intact. None of them changes any other key, counter or warning of this block, and the
debug lines that record them cannot raise.
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from xpcsjax.utils.logging import get_logger

if TYPE_CHECKING:
    from xpcsjax.config.manager import ConfigManager
    from xpcsjax.optimization.nlsq.results import OptimizationResult

logger = get_logger(__name__)

MASK_DESCRIPTION = "exclude_t0_row_col_and_diagonal"


def sigma_source(result: OptimizationResult, mode: str) -> str:
    """Name the ``sigma`` that ``reduced_chi_squared`` was normalized with.

    * ``"far_lag_estimate"`` — ``two_component``: SSR / (var(c2 at lag >= n_t/2) * dof),
      falling back to plain MSE when that estimate is degenerate.
    * ``"data"`` — homodyne fit carrying the data's own (heteroscedastic) ``sigma``.
    * ``"default_constant_0.01"`` — homodyne fit with no data ``sigma`` that ran
      through the engine residual (``StratifiedResidualFunctionJIT``, which
      reports ``stratification_diagnostics``): the residual divides by the
      ``_DEFAULT_SIGMA = 0.01`` placeholder (``residual_jit.py``,
      ``_sigma_is_unit`` is False for a 0.01 array), so chi2 is ``SSR / 1e-4``
      — an arbitrary absolute scale.
    * ``"none_unweighted"`` — homodyne fit with no data ``sigma`` on the
      ``NLSQWrapper`` standard / full-copy-stratified paths: a uniform sigma is
      dropped before the solver (``wrapper.py``, "Sigma weighting" block), so
      chi2 is the raw SSR (verified: ``chi2 / SSR == 1`` on both).
    * ``"data_uniform_dropped"`` — a supplied ``sigma`` that is the same everywhere:
      the standard route drops it, so chi2 is the raw SSR, not SSR / sigma**2.
    * ``"default_constant_0.01+shear_weights"`` — CMA-ES with shear weighting,
      which divides the placeholder by the per-angle weights.
    * ``"data_dropped"`` — the opt-in ``NLSQAdapter`` ignored a ``sigma`` that varies
      from point to point, so chi2 is the raw SSR.

    A route that records what it divided by in ``device_info["sigma_basis"]``
    (standard, sequential, out-of-core, stratified least squares, hybrid streaming,
    CMA-ES, the adapter) is reported as recorded; the rules above, which go by whether
    the caller supplied a ``sigma``, are the fallback for a result that records
    nothing (a result loaded from an older file).
    """
    if mode == "two_component":
        return "far_lag_estimate"
    recorded = (getattr(result, "device_info", None) or {}).get("sigma_basis")
    if recorded is not None:
        return str(recorded)
    if not bool(getattr(result, "sigma_is_default", False)):
        return "data"
    if getattr(result, "stratification_diagnostics", None) is not None:
        return "default_constant_0.01"
    return "none_unweighted"


def _off_diagonal_mask(n_t: int) -> np.ndarray:
    m = np.ones((n_t, n_t), dtype=bool)
    m[0, :] = False
    m[:, 0] = False
    np.fill_diagonal(m, False)
    return m


def _phi_pairing_verified(mode: str, phi_angles: np.ndarray) -> bool:
    """Whether row ``i`` of the fitted surfaces is known to belong to ``phi_angles[i]``.

    The homodyne family maps rows to its sorted angle slots inside the evaluator, so
    the pairing always holds. ``two_component`` is trusted only for finite, strictly
    increasing angles: other orders may be restored by the fit route in a layout this
    module cannot verify (conservative; widening it needs a per-route audit).
    """
    if mode != "two_component":
        return True
    return bool(np.all(np.isfinite(phi_angles)) and np.all(np.diff(phi_angles) > 0))


def _debug_trace(message: str, *args: Any) -> None:
    """Log a debug line with the active traceback; a failing log handler must not escape.

    Called from the noise-scale error boundaries, whose contract is that nothing in
    them can raise into the metric.
    """
    with contextlib.suppress(Exception):
        logger.debug(message, *args, exc_info=True)


def _log_noise_summary(summary: dict[str, float]) -> None:
    """Log the median far-lag scatter of the data and of the residual (one INFO line)."""
    logger.info(
        "Far-lag scatter (advisory, not the fit's sigma): median data=%.4g, median residual=%.4g",
        summary["data_scatter_median"],
        summary["residual_scatter_median"],
    )


def compute_fit_quality(
    result: OptimizationResult,
    data: dict[str, Any],
    config_manager: ConfigManager,
) -> dict[str, Any]:
    """Compute the NRMSE block for ``result`` against ``data``.

    Returns a JSON-safe dict with ``nrmse``, ``rms_residual``, ``c2_std``,
    ``n_valid``, ``n_angles_evaluated``, ``mask`` and ``sigma_source``. Angles
    whose model evaluation raises are skipped (counted in
    ``n_angles_failed``, warned once); if none evaluate, ``nrmse`` is ``NaN``
    and a warning names the failure.

    When the advisory far-lag scatter diagnostic succeeds the dict also carries
    ``noise_scale`` (:func:`xpcsjax.service.noise_scale.build_noise_scale_block`).
    That key is absent when its setup or assembly failed; the failure is logged at
    debug level and no other key, counter or warning changes.

    Raises
    ------
    ValueError
        ``c2_exp`` angle count differs from ``phi_angles_list`` (data-integrity
        fault; never silently truncated).
    """
    # ponytail: the per-angle model evaluator + scaling-layout unpackers live in
    # viz (pulls in matplotlib). Moving them under optimization/ is the upgrade
    # path if a matplotlib-free fit worker ever matters. The evaluator is the
    # fit-time model for every mode (heterodyne: the stateful HeterodyneModel
    # the fit ran), so the metric and the plots see the same surface.
    from xpcsjax.viz.nlsq_plots import _evaluate_c2_per_angle

    cfg = config_manager.get_config()
    mode = str(cfg.get("analysis_mode", ""))
    model = config_manager.get_model()

    c2_exp = np.asarray(data["c2_exp"], dtype=np.float64)
    phi_angles = np.asarray(data["phi_angles_list"], dtype=np.float64).ravel()
    if c2_exp.shape[0] != phi_angles.size:
        raise ValueError(
            f"c2_exp has {c2_exp.shape[0]} angles but phi_angles_list has {phi_angles.size}"
        )
    n_phi = int(phi_angles.size)
    # A failed solve leaves a meaningless parameter vector: skip every fit-dependent
    # computation (and the finite INFO score) and keep only the data-only diagnostics.
    fit_failed = getattr(result, "convergence_status", None) == "failed"

    # Heterodyne: build the fit-time model ONCE and reuse it for every angle
    # (the evaluator would otherwise rebuild it per call).
    hetero_model = None
    if mode == "two_component" and not fit_failed:
        from xpcsjax.core.heterodyne_model_stateful import HeterodyneModel

        hetero_model = HeterodyneModel.from_config(cfg)
        hetero_model.sync_time_axis(
            np.arange(c2_exp.shape[1], dtype=np.float64),
            n_tail_clamped=int(data.get("frames_clamped_at_end", 0) or 0),
        )

    eval_kwargs: dict[str, Any] = {} if hetero_model is None else {"heterodyne_model": hetero_model}

    def _c2_fit(i: int) -> np.ndarray:
        return np.asarray(
            _evaluate_c2_per_angle(
                model, result, data, cfg, float(phi_angles[i]), phi_index=i, **eval_kwargs
            ),
            dtype=np.float64,
        )

    # Far-lag scatter diagnostic (advisory). It only consumes the outcomes of the loop
    # below; its own error boundary keeps any failure away from the metric.
    noise_records: dict[str, dict[str, Any]] | None = None
    pairing_ok = True
    try:
        from xpcsjax.service.noise_scale import (
            build_noise_scale_block,
            far_lag_pair,
            unavailable,
        )

        pairing_ok = _phi_pairing_verified(mode, phi_angles)
        noise_records = {}
    except Exception:
        _debug_trace("fit_quality: noise_scale setup failed; block dropped")

    def _noise_record(i: int, residual: np.ndarray | None, reason: str | None) -> None:
        """Store the scatter record of angle ``i``; never raises, never touches the metric."""
        nonlocal noise_records
        if noise_records is None:
            return
        try:
            try:
                record = far_lag_pair(c2_exp[i], residual, residual_reason=reason)
            except Exception:
                _debug_trace("fit_quality: noise_scale failed for angle %d", i)
                failed = unavailable("computation_failed")
                record = {
                    "support": "data_finite",
                    "data": failed,
                    "residual": dict(failed),
                    "residual_to_data_ratio": float("nan"),
                }
            record["phi_deg"] = float(phi_angles[i])
            noise_records[str(i)] = record
        except Exception:
            # Drop the block rather than publish a partial angle set.
            _debug_trace("fit_quality: noise_scale record failed; block dropped")
            noise_records = None

    ssr = 0.0
    obs_vals: list[np.ndarray] = []  # masked data values, for the pooled std
    n_failed = 0
    first_failure: str | None = None
    for i in range(n_phi):
        if fit_failed:
            _noise_record(i, None, "fit_failed")
            continue
        try:
            c2_fit = _c2_fit(i)
        except Exception as exc:  # best-effort: one bad angle must not kill the metric
            n_failed += 1
            first_failure = first_failure or f"angle {i} (phi={phi_angles[i]:.2f}): {exc!r}"
            _noise_record(i, None, "evaluation_failed")
            continue
        obs = c2_exp[i]
        if c2_fit.shape != obs.shape or obs.ndim != 2 or obs.shape[0] != obs.shape[1]:
            n_failed += 1
            first_failure = first_failure or (
                f"angle {i} (phi={phi_angles[i]:.2f}): fitted surface shape "
                f"{c2_fit.shape} != data shape {obs.shape}"
            )
            _noise_record(i, None, "shape_mismatch")
            continue
        mask = _off_diagonal_mask(obs.shape[0])
        r = obs - c2_fit
        if pairing_ok:
            _noise_record(i, r, None)
        else:
            _noise_record(i, None, "pairing_unverified")
        mask &= np.isfinite(r)
        if not mask.any():
            continue
        ssr += float(np.sum(r[mask] ** 2))
        obs_vals.append(obs[mask])

    if first_failure is not None:
        logger.warning(
            "fit_quality: %d of %d angle(s) could not be evaluated; first failure: %s",
            n_failed,
            n_phi,
            first_failure,
        )

    n_valid = int(sum(v.size for v in obs_vals))
    if n_valid > 1:
        c2_std = float(np.std(np.concatenate(obs_vals)))
        rms = math.sqrt(ssr / n_valid)
        nrmse = rms / c2_std if c2_std > 0 else float("nan")
    else:
        c2_std = rms = nrmse = float("nan")

    block = {
        "nrmse": nrmse,
        "rms_residual": rms,
        "c2_std": c2_std,
        "n_valid": n_valid,
        "n_angles_evaluated": 0 if fit_failed else n_phi - n_failed,
        "n_angles_failed": n_failed,
        "mask": MASK_DESCRIPTION,
        "sigma_source": sigma_source(result, mode),
    }
    if fit_failed:
        logger.warning("fit_quality: fit failed; fit-dependent metrics withheld (reported as NaN).")
    else:
        logger.info(
            "Fit quality (mode-agnostic): nrmse=%.4g (rms=%.4g / c2_std=%.4g, n_valid=%d); "
            "reduced_chi_squared=%.4g normalized by sigma_source=%s",
            nrmse,
            rms,
            c2_std,
            n_valid,
            float(result.reduced_chi_squared),
            block["sigma_source"],
        )
    if noise_records is not None:
        try:
            noise_block = build_noise_scale_block(noise_records)
        except Exception:
            _debug_trace("fit_quality: noise_scale assembly failed; block dropped")
        else:
            block["noise_scale"] = noise_block  # only after the whole block assembled
            try:  # the summary line has its own boundary: a log failure keeps the block
                _log_noise_summary(noise_block["summary"])
            except Exception:
                _debug_trace("fit_quality: noise_scale summary log failed")
    return block


def attach_fit_quality(
    result: OptimizationResult,
    data: dict[str, Any],
    config_manager: ConfigManager,
) -> None:
    """Best-effort: store the NRMSE block under ``result.nlsq_diagnostics["fit_quality"]``.

    Never raises — a metric failure must not break a completed fit.
    """
    try:
        block = compute_fit_quality(result, data, config_manager)
    except Exception as exc:
        logger.warning("fit_quality: metric unavailable (%s: %s)", type(exc).__name__, exc)
        return
    if getattr(result, "convergence_status", None) == "failed":
        # A failed solve leaves a meaningless parameter vector; a finite NRMSE of it
        # would read as a quality score. Keep the block, withhold the number.
        # Defensive: compute_fit_quality already NaNs these for a failed result.
        for key in ("nrmse", "rms_residual", "c2_std"):
            if key in block:
                block[key] = float("nan")
        logger.warning("fit_quality: fit failed; NRMSE withheld (reported as NaN).")
    if result.nlsq_diagnostics is None:
        result.nlsq_diagnostics = {}
    result.nlsq_diagnostics["fit_quality"] = block
