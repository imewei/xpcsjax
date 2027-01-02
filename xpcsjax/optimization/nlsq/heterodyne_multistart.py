"""Heterodyne joint multistart (Phase 1).

Wires the ``optimization.nlsq.multi_start`` config section into the heterodyne
(``two_component``) path. Mirrors the xpcsjax homodyne pattern
(``core.fit_nlsq_multistart``): each Latin-Hypercube start re-runs the whole
joint multi-phi fit, then a final authoritative fit from the winning start
produces the heterodyne ``OptimizationResult`` with full ``nlsq_diagnostics``.

Heterodyne multistart runs **sequentially**: the single-fit worker closes over a
JAX ``HeterodyneModel`` that is not process-picklable, so parallel workers
(``n_workers > 1``) are deferred to a follow-up.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from xpcsjax.optimization.nlsq.config import safe_str
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig, safe_float, safe_int
from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_multi_phi
from xpcsjax.optimization.nlsq.multistart import (
    MIXED_LATIN_HYPERCUBE,
    MultiStartConfig,
    SingleStartResult,
    run_multistart_nlsq,
)
from xpcsjax.optimization.nlsq.results import OptimizationResult
from xpcsjax.optimization.nlsq.robust_loss import ranking_costs, take_cost
from xpcsjax.utils.logging import get_logger

if TYPE_CHECKING:
    from xpcsjax.core.heterodyne_model_stateful import HeterodyneModel

logger = get_logger(__name__)


def build_multistart_config(ms_dict: dict[str, Any]) -> MultiStartConfig:
    """Build a ``MultiStartConfig`` from the nested ``multi_start`` config dict.

    ``n_workers`` is clamped to 1 (sequential): the heterodyne single-fit worker
    closes over a JAX model that cannot be pickled for ``ProcessPoolExecutor``.
    """
    requested_workers = safe_int(ms_dict.get("n_workers", 0) or 0, 0)
    if requested_workers not in (0, 1):
        logger.warning(
            "Heterodyne multistart runs sequentially; ignoring n_workers=%d "
            "(parallel heterodyne multistart is a follow-up).",
            requested_workers,
        )
    strategy = str(safe_str(ms_dict.get("sampling_strategy"), "latin_hypercube"))
    if strategy == MIXED_LATIN_HYPERCUBE:
        raise ValueError(
            f"multi_start.sampling_strategy {strategy!r} is only available for laminar_flow; "
            "use 'latin_hypercube' or 'random' with two_component."
        )
    if strategy not in ("latin_hypercube", "random"):
        logger.warning(
            "multi_start.sampling_strategy must be 'latin_hypercube' or 'random', got: %r; "
            "drawing the starts with 'random'.",
            strategy,
        )
    return MultiStartConfig(
        enable=bool(ms_dict.get("enable", False)),
        n_starts=safe_int(ms_dict.get("n_starts"), 10),
        seed=safe_int(ms_dict.get("seed"), 42),
        sampling_strategy=strategy,
        n_workers=1,
        use_screening=bool(ms_dict.get("use_screening", False)),
        screen_keep_fraction=safe_float(ms_dict.get("screen_keep_fraction"), 0.5),
        refine_top_k=safe_int(ms_dict.get("refine_top_k"), 3),
        refinement_ftol=safe_float(ms_dict.get("refinement_ftol"), 1e-12),
        degeneracy_threshold=safe_float(ms_dict.get("degeneracy_threshold"), 0.1),
    )


def fit_nlsq_multistart_heterodyne(
    model: HeterodyneModel,
    c2: np.ndarray,
    phi: list[float] | np.ndarray,
    nlsq_cfg: NLSQConfig,
    weights: np.ndarray | None,
    ms_cfg: MultiStartConfig,
) -> OptimizationResult:
    """Run joint multi-phi multistart, then re-fit once from the best start.

    Each Latin-Hypercube start sets the model's varying physics initial values
    and re-runs ``fit_nlsq_multi_phi``. The winning start is re-fit once to
    produce the authoritative heterodyne ``OptimizationResult``.
    """
    # Quiet solver (NLSQConfig.verbose=0) means no multistart progress bar either.
    solver_verbose = int(getattr(nlsq_cfg, "verbose", 1))
    ms_cfg = replace(
        ms_cfg,
        enable_progress_bar=ms_cfg.enable_progress_bar and solver_verbose > 0,
        verbose=min(ms_cfg.verbose, solver_verbose),
    )
    pm = model.param_manager
    varying_names = list(pm.varying_names)
    lower, upper = pm.get_bounds()
    bounds = np.column_stack([np.asarray(lower), np.asarray(upper)])

    c2 = np.asarray(c2)
    phi = np.asarray(phi)
    data = {"c2_exp": c2, "phi_angles_list": phi}

    # Under a non-linear loss each start's fit is kept with the model state it left, so the
    # winner is returned as fitted (a rerun from its seed need not reproduce it). Keyed by the
    # fitted vector, not the seed: two starts with one seed can fit differently (each begins
    # from the scaling state the previous fit left), and the later must not replace the winner.
    loss = str(getattr(nlsq_cfg, "loss", "linear"))
    ms_cfg = replace(ms_cfg, ranking_loss=loss)
    fitted_starts: dict[bytes, tuple[OptimizationResult, tuple[np.ndarray, ...]]] = {}

    def _vector_key(vector: np.ndarray) -> bytes:
        return np.ascontiguousarray(vector, dtype=np.float64).tobytes()

    def _single_fit(_data, start_params):
        import time

        t0 = time.perf_counter()
        start_params = np.asarray(start_params, dtype=np.float64)
        try:
            # reseed_initial_values (not update_values) — fit_nlsq_multi_phi reads
            # param_manager.get_initial_values(), which is pinned to the frozen
            # construction-time snapshot and ignores plain update_values(). Without
            # this every multistart candidate silently re-solved the SAME starting
            # point (the config's initial_parameters), defeating multistart.
            pm.reseed_initial_values(
                {name: float(v) for name, v in zip(varying_names, start_params, strict=True)}
            )
            with ranking_costs():
                res = fit_nlsq_multi_phi(model, c2, phi, nlsq_cfg, weights)
            cost = take_cost(res)
            key = _vector_key(res.parameters)
            held = fitted_starts.get(key)
            # A failed fit never overwrites a successful one landing on the same vector.
            if loss != "linear" and (held is None or not held[0].success or res.success):
                fitted_starts[key] = (
                    res,
                    (
                        np.array(pm.get_full_values(), dtype=np.float64),
                        np.array(model.scaling.contrast, dtype=np.float64),
                        np.array(model.scaling.offset, dtype=np.float64),
                    ),
                )
            return SingleStartResult(
                start_idx=0,
                initial_params=start_params,
                final_params=np.asarray(res.parameters, dtype=np.float64),
                chi_squared=float(res.chi_squared),
                reduced_chi_squared=float(getattr(res, "reduced_chi_squared", res.chi_squared)),
                success=bool(getattr(res, "success", True)),
                message=str(getattr(res, "message", "")),
                wall_time=time.perf_counter() - t0,
                data_cost=cost,
            )
        except (ValueError, RuntimeError, TypeError, FloatingPointError) as exc:
            return SingleStartResult(
                start_idx=0,
                initial_params=start_params,
                final_params=start_params,
                chi_squared=float("inf"),
                success=False,
                message=str(exc),
                wall_time=time.perf_counter() - t0,
            )

    def _cost_func(params):
        params = np.asarray(params, dtype=np.float64)
        if np.any(params <= lower) or np.any(params >= upper):
            return 1e20
        center = (lower + upper) / 2.0
        scale = upper - lower
        return float(np.sum(((params - center) / scale) ** 2))

    custom_starts = [pm.get_initial_values().astype(float).tolist()]

    logger.info("Heterodyne joint multistart: %d starts (sequential)", ms_cfg.n_starts)
    ms_result = run_multistart_nlsq(
        data=data,
        bounds=bounds,
        config=ms_cfg,
        single_fit_func=_single_fit,
        cost_func=_cost_func if ms_cfg.use_screening else None,
        custom_starts=custom_starts,
    )

    best_start = np.asarray(ms_result.best.initial_params, dtype=np.float64)
    pm.reseed_initial_values(
        {name: float(v) for name, v in zip(varying_names, best_start, strict=True)}
    )
    kept = fitted_starts.get(_vector_key(ms_result.best.final_params))
    if kept is not None:
        # The winner as it was fitted: its result, and the model state that fit left.
        final, (full_values, contrast, offset) = kept
        model.set_params(full_values)
        model.scaling.contrast[:] = contrast
        model.scaling.offset[:] = offset
    else:
        final = fit_nlsq_multi_phi(model, c2, phi, nlsq_cfg, weights)
    if loss != "linear" and not ms_result.best.success:
        # Starts returned results but none had a finite configured cost: report failed.
        # (A start that raised is never cached; if all raised, the rerun above raises.)
        final.convergence_status = "failed"

    # Attach multistart provenance. nlsq_diagnostics defaults to None on
    # OptimizationResult, so initialise it rather than silently dropping the
    # metadata when the joint result carried no diagnostics dict.
    diagnostics = getattr(final, "nlsq_diagnostics", None)
    if not isinstance(diagnostics, dict):
        diagnostics = {}
        final.nlsq_diagnostics = diagnostics
    diagnostics["multistart"] = {
        "n_starts": ms_cfg.n_starts,
        "best_start_idx": ms_result.best.start_idx,
        "n_unique_basins": ms_result.n_unique_basins,
        "degeneracy_detected": ms_result.degeneracy_detected,
    }
    return final
