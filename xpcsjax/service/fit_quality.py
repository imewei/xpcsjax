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
``quality_flag`` (that stays on ``reduced_chi_squared``).
"""

from __future__ import annotations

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

    # Heterodyne: build the fit-time model ONCE and reuse it for every angle
    # (the evaluator would otherwise rebuild it per call).
    hetero_model = None
    if mode == "two_component":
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

    ssr = 0.0
    obs_vals: list[np.ndarray] = []  # masked data values, for the pooled std
    n_failed = 0
    first_failure: str | None = None
    for i in range(n_phi):
        try:
            c2_fit = _c2_fit(i)
        except Exception as exc:  # best-effort: one bad angle must not kill the metric
            n_failed += 1
            first_failure = first_failure or f"angle {i} (phi={phi_angles[i]:.2f}): {exc!r}"
            continue
        obs = c2_exp[i]
        if c2_fit.shape != obs.shape or obs.ndim != 2 or obs.shape[0] != obs.shape[1]:
            n_failed += 1
            first_failure = first_failure or (
                f"angle {i} (phi={phi_angles[i]:.2f}): fitted surface shape "
                f"{c2_fit.shape} != data shape {obs.shape}"
            )
            continue
        mask = _off_diagonal_mask(obs.shape[0])
        r = obs - c2_fit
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
        "n_angles_evaluated": n_phi - n_failed,
        "n_angles_failed": n_failed,
        "mask": MASK_DESCRIPTION,
        "sigma_source": sigma_source(result, mode),
    }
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
    if result.nlsq_diagnostics is None:
        result.nlsq_diagnostics = {}
    result.nlsq_diagnostics["fit_quality"] = block
