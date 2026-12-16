"""Heterodyne stratified least-squares solver.

Mirrors the homodyne stratified-LS path (strategies/stratified_ls.py) for the
heterodyne two_component model. Reuses the model-agnostic chunking helpers and
adds a heterodyne-specific joint pointwise residual whose per-angle scaling is
expanded from the varying parameter vector each iteration.

Parameter packing is canonical scaling-first ([scaling | physics]) to match the
rest of the heterodyne result handling (Phase 1+2). The objective equals the
in-memory joint fit's objective; the only intended behavioral change is the
seed-42 pre-shuffle. ``constant`` freezes the per-angle scaling from quantiles
and solves physics-only (n_scaling = 0).
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from xpcsjax.optimization.nlsq.config import safe_float, safe_int
from xpcsjax.optimization.nlsq.covariance import (
    _chunked_jacfwd_dense,
    finalize_covariance,
    gauss_newton_covariance,
    unidentified_names,
)
from xpcsjax.optimization.nlsq.heterodyne_memory import (
    NLSQStrategy,
    select_nlsq_strategy,
)
from xpcsjax.optimization.nlsq.heterodyne_result_builder import (
    build_failed_result,
    labelled_pair,
)
from xpcsjax.optimization.nlsq.robust_loss import (
    data_cost,
    host_cost,
    keeps_candidate,
    layer_candidate_cost,
    robust_cost,
)
from xpcsjax.optimization.nlsq.strategies.chunking import (
    compute_stratification_diagnostics,
    create_angle_stratified_indices,
    estimate_stratification_memory,
)

if TYPE_CHECKING:
    from xpcsjax.optimization.nlsq.anti_degeneracy_controller import (
        AntiDegeneracyController,
    )

_SHUFFLE_SEED = 42


def reorder_for_stratification(
    phi_flat: np.ndarray,
    target_chunk_size: int = 100_000,
    *,
    shuffle: bool = True,
    seed: int = _SHUFFLE_SEED,
) -> tuple[np.ndarray, list[int]]:
    """Return a permutation that angle-stratifies (and optionally shuffles) points.

    Parameters
    ----------
    phi_flat : np.ndarray
        Per-point angle labels, shape ``(N,)``.
    target_chunk_size : int
        Interleaved-stratification chunk target (model-agnostic, from chunking.py).
    shuffle : bool
        If True, apply a fixed-seed PRE-shuffle to the flat point order BEFORE
        stratification, then compose back. Stratification is re-derived from the
        relabeled angles, so each chunk keeps its balanced angle multiset; only
        WHICH concrete points fill each angle's slots changes (homodyne
        local-minimum-avoidance parity — alters trajectory, not objective). With
        ``shuffle=False`` the behavior is identical to no shuffle (seed-invariant).
    seed : int
        Pre-shuffle seed (fixed at 42 for reproducibility; matches homodyne).

    Returns
    -------
    (perm, chunk_sizes) : tuple[np.ndarray, list[int]]
        ``perm`` reorders any per-point array; ``chunk_sizes`` are the
        interleaved chunk sizes from stratification.
    """
    phi_flat = np.asarray(phi_flat)
    n = len(phi_flat)
    if shuffle:
        rng = np.random.RandomState(seed)
        pre = rng.permutation(n)  # pre-shuffle the flat point order
    else:
        pre = np.arange(n)
    # Stratify the (pre-shuffled) labels, then compose back so chunk balance is
    # preserved. ``strat_perm`` indexes ``phi_flat[pre]``, so ``pre[strat_perm]``
    # maps back to the original point indices.
    strat_perm, chunk_sizes = create_angle_stratified_indices(phi_flat[pre], target_chunk_size)
    perm = pre[np.asarray(strat_perm, dtype=np.int64)]
    return perm, list(chunk_sizes)


def _emit_anti_degeneracy_parity_banners(
    *,
    anti_degeneracy_dict: dict | None,
    phi_deg: np.ndarray,
    n_physical: int,
) -> AntiDegeneracyController | None:
    """Instantiate the shared AntiDegeneracyController for laminar-parity banners.

    Mirrors laminar's ``fit_with_stratified_least_squares``: instantiating the
    controller emits the ``ANTI-DEGENERACY: Layer 2/3/4`` + mode setup banners
    and builds the L2/L3/L4 components per the config enable flags. L5 is gated
    off for ``two_component`` by ``_LAYER_GATES``. This is purely for log/
    diagnostic-surface parity — the numeric single-solve path is unchanged, and
    the flat ``hierarchical_active`` / ``regularization_active`` markers stay
    ``False`` exactly as laminar reports them on its stratified path.

    Best-effort: returns the controller, or ``None`` if no config is provided or
    construction fails (a banner failure must never break the fit).
    """
    if not isinstance(anti_degeneracy_dict, dict) or not anti_degeneracy_dict:
        return None
    try:
        from xpcsjax.config.parameter_registry import AnalysisMode
        from xpcsjax.optimization.nlsq import heterodyne_logging as _hlog
        from xpcsjax.optimization.nlsq.anti_degeneracy_controller import (
            AntiDegeneracyController,
        )

        # Frame the controller's "Enabled: True" Layer 2/3/4 banners (logged on
        # construction below) as CONFIGURATION, so they are not misread as
        # contradicting the honest [AS EXECUTED] summary at fit end.
        _hlog.log_configured_layers_preamble()

        # The controller does not know two_component's "adaptive"/"tikhonov" names.
        reg = anti_degeneracy_dict.get("regularization")
        if isinstance(reg, dict) and reg.get("mode") in ("adaptive", "tikhonov"):
            mode = "relative" if reg["mode"] == "adaptive" else "absolute"
            anti_degeneracy_dict = {**anti_degeneracy_dict, "regularization": {**reg, "mode": mode}}

        phi_rad = np.deg2rad(np.asarray(phi_deg, dtype=np.float64))
        return AntiDegeneracyController.from_config(
            config_dict=anti_degeneracy_dict,
            n_phi=int(phi_rad.shape[0]),
            phi_angles=phi_rad,
            n_physical=int(n_physical),
            per_angle_scaling=True,
            is_laminar_flow=False,
            analysis_mode=AnalysisMode.TWO_COMPONENT,
        )
    except Exception as exc:  # best-effort: banners must never break a fit
        from xpcsjax.utils.logging import get_logger as _get_logger

        _get_logger(__name__).warning(
            "Anti-degeneracy parity banners skipped (controller init failed: %s)", exc
        )
        return None


def make_scaling_expander(
    per_angle_mode: str,
    n_phi: int,
    *,
    frozen: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[Callable[[jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]], int]:
    """Return ``(expander, n_scaling_params)`` for the active per-angle mode.

    ``expander(scaling_head) -> (contrast[n_phi], offset[n_phi])`` maps the varying
    scaling parameters (the canonical scaling-first HEAD of the joint vector) to
    per-angle contrast/offset arrays.

    - ``constant``: ``n_scaling = 0``. The scaling head is empty; the per-angle
      contrast/offset are FROZEN to the quantile arrays passed via ``frozen``
      (the optimizer solves physics-only).
    - ``averaged``: 2 params (one contrast, one offset) broadcast to all angles.
    - ``individual``: ``2*n_phi`` params (contrast block then offset block).

    Any unrecognized mode raises ``NotImplementedError`` (the stratified-LS
    engine supports only the three modes above).
    """
    if per_angle_mode == "constant":
        if frozen is None:
            raise ValueError(
                "constant mode requires frozen=(contrast[n_phi], offset[n_phi]) "
                "(the per-angle quantile arrays); scaling is not optimized"
            )
        frozen_c = jnp.asarray(frozen[0], dtype=jnp.float64)
        frozen_o = jnp.asarray(frozen[1], dtype=jnp.float64)

        def expand(s: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
            # The (empty) scaling head ``s`` is ignored; per-angle scaling is frozen.
            # (Param name matches the other branches so mypy sees identical
            # conditional-variant signatures.)
            return frozen_c, frozen_o

        return expand, 0

    if per_angle_mode == "averaged":

        def expand(s: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
            return jnp.full((n_phi,), s[0]), jnp.full((n_phi,), s[1])

        return expand, 2

    if per_angle_mode == "individual":

        def expand(s: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
            return s[:n_phi], s[n_phi : 2 * n_phi]

        return expand, 2 * n_phi

    raise NotImplementedError(
        f"stratified-LS does not support per_angle_mode={per_angle_mode!r} "
        "(supported: constant, averaged, individual)"
    )


def build_joint_pointwise_residual(
    *,
    model: Any,
    stratified_data: Any,
    per_angle_mode: str,
    init_scaling: np.ndarray,
    frozen: tuple[np.ndarray, np.ndarray] | None = None,
    perm: np.ndarray | None = None,
) -> tuple[Callable[[np.ndarray], jnp.ndarray], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a flat pointwise residual with VARYING per-angle scaling.

    Unlike :func:`build_heterodyne_pointwise_model` (which bakes the per-angle
    contrast/offset in as FIXED quantile arrays), this residual expands the
    per-angle scaling from the HEAD of the joint parameter vector each
    iteration via ``make_scaling_expander``. Parameter packing is canonical
    scaling-first: ``params = [scaling (n_scaling) | physics (n_physics)]``.

    Parameters
    ----------
    model :
        Configured ``HeterodyneModel`` (provides ``param_manager``, ``q``, ``dt``).
    stratified_data :
        Flat heterodyne data from ``build_heterodyne_stratified_data``.
    per_angle_mode :
        One of the modes accepted by ``make_scaling_expander``
        (``"constant"`` / ``"averaged"`` / ``"individual"``).
    init_scaling :
        Mode-appropriate initial scaling head seed (the driver computes this).
        Length must equal ``n_scaling`` for the active mode: ``0`` for constant
        (frozen scaling), ``2`` for averaged, ``2*n_phi`` for individual.
    frozen :
        Optional ``(contrast[n_phi], offset[n_phi])`` frozen per-angle quantile
        arrays, required by ``constant`` mode (the optimizer solves physics-only).
    perm :
        Optional permutation of the flat support (objective-invariant reorder /
        shuffle used by the stratified-LS path). ``None`` keeps native order.

    Returns
    -------
    residual_fn : callable
        ``residual_fn(params) -> jnp.ndarray`` of length ``meta["n_data_points"]``.
    x_data : np.ndarray, (N, 3) int32
        ``[phi_idx, t1_idx, t2_idx]`` per point (post-``perm`` if given).
    y_data : np.ndarray, (N,) float64
        Observed C2 values (post-``perm`` if given).
    p0_full : np.ndarray, (n_scaling + n_physics,) float64
        Scaling-first initial joint vector.
    meta : dict
        ``build_heterodyne_pointwise_model``'s meta plus
        ``{"n_physics", "n_phi", "n_scaling"}``.
    """
    from xpcsjax.core.heterodyne_jax_backend import compute_c2_heterodyne_pointwise
    from xpcsjax.optimization.nlsq.strategies.heterodyne_hybrid_streaming import (
        build_heterodyne_pointwise_model,
    )

    physical_param_names = list(model.param_manager.varying_names)
    # discard the fixed-scaling model_fn; we re-derive the residual below with
    # scaling lifted into the varying params.
    _fixed_fn, x_data, y_data, _p0_physics, meta = build_heterodyne_pointwise_model(
        stratified_data=stratified_data,
        model=model,
        physical_param_names=physical_param_names,
    )
    sigma = meta.get("sigma")

    # Optional reorder/shuffle of the flat support (objective-invariant).
    if perm is not None:
        perm = np.asarray(perm, dtype=np.int64)
        x_data = x_data[perm]
        y_data = y_data[perm]
        if sigma is not None:
            sigma = np.asarray(sigma)[perm]

    n_physics = int(model.param_manager.n_varying)
    n_phi = int(np.asarray(meta["phi_unique"]).shape[0])
    expander, n_scaling = make_scaling_expander(per_angle_mode, n_phi, frozen=frozen)

    fixed_full_jax = jnp.asarray(model.param_manager.get_full_values(), dtype=jnp.float64)
    varying_indices_jax = jnp.array(list(model.param_manager.varying_indices), dtype=jnp.int32)
    tied_idx_pairs = model.param_manager.tied_idx_pairs
    # Use the SAME time grid the pointwise kernel was indexed against (the
    # t1_idx/t2_idx in x_data address THIS array, not necessarily model.t).
    t_jax = jnp.asarray(meta["t_unique"], dtype=jnp.float64)
    q_val = float(model.q)
    dt_val = float(model.dt)
    phi_unique_jax = jnp.asarray(meta["phi_unique"], dtype=jnp.float64)
    x_jax = jnp.asarray(x_data, dtype=jnp.int32)
    y_jax = jnp.asarray(y_data, dtype=jnp.float64)
    inv_sigma_jax = (
        jnp.asarray(1.0 / np.asarray(sigma, dtype=np.float64), dtype=jnp.float64)
        if sigma is not None
        else None
    )

    @jax.jit
    def residual_fn(params: np.ndarray) -> jnp.ndarray:
        # Use a distinct local for the JAX-converted vector so the numpy-typed
        # ``params`` argument is not reassigned to a jnp Array (keeps mypy happy
        # at the numpy/JAX boundary without changing behavior).
        p = jnp.asarray(params, dtype=jnp.float64)
        scaling = p[:n_scaling]
        physics = p[n_scaling:]
        contrast, offset = expander(scaling)
        full = fixed_full_jax.at[varying_indices_jax].set(physics)
        for child_idx, parent_idx in tied_idx_pairs:
            full = full.at[child_idx].set(full[parent_idx])
        phi_idx = x_jax[:, 0]
        t1_idx = x_jax[:, 1]
        t2_idx = x_jax[:, 2]
        model_vals = compute_c2_heterodyne_pointwise(
            full,
            t_jax,
            q_val,
            dt_val,
            phi_unique=phi_unique_jax,
            phi_idx=phi_idx,
            t1_idx=t1_idx,
            t2_idx=t2_idx,
            contrast=contrast,
            offset=offset,
        )
        resid = jnp.squeeze(model_vals) - y_jax
        if inv_sigma_jax is not None:
            # Zero masked pixels BEFORE the multiply: NaN/inf data * 0 would be NaN.
            resid = jnp.where(inv_sigma_jax > 0, resid, 0.0) * inv_sigma_jax
        return resid

    init_scaling = np.asarray(init_scaling, dtype=np.float64)
    if init_scaling.shape[0] != n_scaling:
        raise ValueError(
            f"init_scaling has length {init_scaling.shape[0]} but per_angle_mode="
            f"{per_angle_mode!r} (n_phi={n_phi}) requires n_scaling={n_scaling}"
        )
    p0_full = np.concatenate(
        [
            init_scaling,
            np.asarray(model.param_manager.get_initial_values(), dtype=np.float64),
        ]
    )
    out_meta = {**meta, "n_physics": n_physics, "n_phi": n_phi, "n_scaling": n_scaling}
    return residual_fn, x_data, y_data, p0_full, out_meta


def _reconstruct_per_angle_scaling(
    params_native: Any,
    *,
    mode: str,
    n_phi: int,
    frozen: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return ``(contrast[n_phi], offset[n_phi])`` from a scaling-first ``[scaling | physics]`` vector.

    The scaling block is the HEAD. ``individual`` reads the per-angle blocks;
    ``averaged`` broadcasts the 2 head scalars; ``constant`` returns the frozen
    quantile arrays (the scaling head is empty).
    """
    head = params_native
    if mode == "individual":
        # NOTE: ``head`` is the FULL ``[scaling | physics]`` joint vector --
        # scaling is just its HEAD, so ``head.shape[0]`` legitimately exceeds
        # ``2*n_phi`` whenever physics params are appended (the normal case).
        # A shape guard here would need the true scaling-block length
        # (``n_scaling``), which this function doesn't receive; callers are
        # responsible for passing the correct ``n_phi``.
        if head.shape[0] < 2 * n_phi:
            raise ValueError(
                f"_reconstruct_per_angle_scaling: individual-mode head has length "
                f"{head.shape[0]}, too short for 2*n_phi={2 * n_phi} (n_phi={n_phi})"
            )
        return head[:n_phi], head[n_phi : 2 * n_phi]
    if mode == "averaged":
        return jnp.full((n_phi,), head[0]), jnp.full((n_phi,), head[1])
    if mode == "constant":
        if frozen is None:
            raise ValueError("constant mode L3 reconstruction requires frozen arrays")
        return jnp.asarray(frozen[0], dtype=jnp.float64), jnp.asarray(frozen[1], dtype=jnp.float64)
    raise NotImplementedError(f"unknown per_angle_mode {mode!r} in L3 reconstruction")


def _safe_std(x: jnp.ndarray) -> jnp.ndarray:
    """Return the population std with a finite (zero) gradient at zero variance.

    ``jnp.std`` is ``sqrt(var)``, whose derivative is NaN at ``var == 0`` -- exactly
    the uniform per-angle scaling seed. The double ``where`` keeps the value
    bit-identical to ``jnp.std`` everywhere (including 0 for a uniform group) and
    gives gradient 0 instead of NaN there.
    """
    var = jnp.var(x)
    pos = var > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, var, 1.0)), 0.0)


def _per_angle_cv(contrasts: jnp.ndarray, offsets: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return ``(contrast_CV, offset_CV)`` with a safe-divide on near-zero means.

    The division ``std / |mean|`` is evaluated in both branches of a ``jnp.where``
    under JIT, so ``mean=0`` produces ``Inf`` in the false branch. We sanitize
    only the denominator (std itself is never unsafe) and keep the mean~0
    fallback as ``std`` -- NOT 0 -- since zeroing the fallback collapses the CV
    to 0 exactly at the near-zero-mean, high-relative-spread case it exists to
    flag.
    """
    c_mean = jnp.mean(contrasts)
    c_std = _safe_std(contrasts)
    c_denom = jnp.where(jnp.abs(c_mean) > 1e-10, jnp.abs(c_mean), 1.0)
    c_cv = jnp.where(jnp.abs(c_mean) > 1e-10, c_std / c_denom, c_std)
    o_mean = jnp.mean(offsets)
    o_std = _safe_std(offsets)
    o_denom = jnp.where(jnp.abs(o_mean) > 1e-10, jnp.abs(o_mean), 1.0)
    o_cv = jnp.where(jnp.abs(o_mean) > 1e-10, o_std / o_denom, o_std)
    return c_cv, o_cv


def _run_hierarchical_layers(
    *,
    residual_fn: Callable[[np.ndarray], jnp.ndarray],
    p0_start: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    n_physics: int,
    n_scaling: int,
    n_phi: int,
    mode: str,
    l3_lambda: float | None,
    frozen: tuple[np.ndarray, np.ndarray] | None = None,
    hier_cfg: dict[str, Any] | None = None,
    loss: str = "linear",
) -> dict[str, Any]:
    """Run the L2 hierarchical alternating solve on the inline residual.

    ``loss`` names the robust loss whose cost over the data rows replaces the sum of
    squares in the scalar objective (``linear`` keeps the sum of squares).

    Mirrors ``strategies/heterodyne_hybrid_streaming.py``'s L2 branch. The joint
    vector is already canonical scaling-first ``[scaling | physics]`` — exactly
    the ``HierarchicalOptimizer``'s convention — so no permutation is needed
    (Phase 3 retired the physics<->scaling permute to identity). L3
    (when ``l3_lambda`` is not None) enters the scalar loss as an SSE-scale
    per-angle-CV penalty (``lambda * (c_CV² + o_CV²) * SSR_data`` over the
    *reconstructed* per-angle scaling — correct for individual). It shapes the
    optimizer search only and never contaminates the reported data-only SSR (the
    caller recomputes chi^2 from the data-only residual at the returned popt).

    ``p0_start`` is the BASELINE solution (not the raw seed): alternating
    optimization from the baseline escapes the gradient-cancellation saddle the
    joint solver stalled in, while never moving below it — so the keep-better
    guard accepts deterministically on well-conditioned data and improves on
    degenerate data. ``hier_cfg`` carries the caller's config-derived iteration /
    tolerance budget so ``execute_layers`` users can bound this (otherwise
    expensive) branch.

    Returns ``{"popt", "n_outer", "success"}`` with ``popt`` in canonical
    ``[scaling | physics]`` layout.
    """
    from xpcsjax.optimization.nlsq.hierarchical import (
        HierarchicalConfig,
        HierarchicalOptimizer,
    )

    hier_cfg = hier_cfg or {}

    # The joint vector is already canonical scaling-first [scaling | physics],
    # which is exactly HierarchicalOptimizer's convention — no permutation needed
    # (Phase 3 retired the physics<->scaling permute to identity).
    p0_hier = np.asarray(p0_start, dtype=np.float64)
    bounds_hier = (
        np.asarray(lower, dtype=np.float64),
        np.asarray(upper, dtype=np.float64),
    )

    def _loss_jax(ph: jnp.ndarray) -> jnp.ndarray:
        # ``ph`` is already scaling-first [scaling | physics]; no un-permute.
        params_native = ph
        # residual_fn is typed numpy-in; JAX arrays are numpy-compatible at runtime
        # (the JAX/numpy boundary the rest of this module also bridges).
        r = residual_fn(params_native)  # type: ignore[arg-type]
        ssr_data = jnp.sum(r**2) if loss == "linear" else robust_cost(r, loss)
        if l3_lambda is not None:
            # SSE-scale per-angle-CV penalty over the RECONSTRUCTED per-angle
            # scaling (relative-mode AdaptiveRegularizer equivalent:
            # ``lambda * cv² * mse * n`` summed over the two groups == ``lambda *
            # (c_CV² + o_CV²) * SSR_data``).
            contrasts, offsets = _reconstruct_per_angle_scaling(
                params_native, mode=mode, n_phi=n_phi, frozen=frozen
            )
            c_cv, o_cv = _per_angle_cv(contrasts, offsets)
            return ssr_data + l3_lambda * (c_cv**2 + o_cv**2) * ssr_data
        return ssr_data

    # JIT both the loss and value-and-grad so HierarchicalOptimizer's many inner
    # evaluations do NOT re-trace the (large) residual graph eagerly on every call
    # — the un-jitted loss made this branch ~100x slower and impractical at ≥1M.
    _loss_jit = jax.jit(_loss_jax)
    _value_and_grad = jax.jit(jax.value_and_grad(_loss_jax))

    def _loss(ph_np: np.ndarray) -> float:
        return float(_loss_jit(jnp.asarray(ph_np)))

    def _grad(ph_np: np.ndarray) -> np.ndarray:
        _val, g = _value_and_grad(jnp.asarray(ph_np))
        return np.asarray(g, dtype=np.float64)

    hier_config = HierarchicalConfig(
        enable=True,
        max_outer_iterations=safe_int(hier_cfg.get("max_outer_iterations"), 5),
        outer_tolerance=safe_float(hier_cfg.get("outer_tolerance"), 1e-6),
        physical_max_iterations=safe_int(hier_cfg.get("physical_max_iterations"), 100),
        per_angle_max_iterations=safe_int(hier_cfg.get("per_angle_max_iterations"), 50),
    )
    optimizer = HierarchicalOptimizer(
        config=hier_config,
        n_phi=n_phi,
        n_physical=n_physics,
    )
    hier_result = optimizer.fit(
        loss_fn=_loss,
        grad_fn=_grad,
        p0=np.asarray(p0_hier, dtype=np.float64),
        bounds=bounds_hier,
        outer_iteration_callback=None,  # no shear update for heterodyne
    )
    popt_native = np.asarray(hier_result.x, dtype=np.float64)
    return {
        "popt": popt_native,
        "n_outer": int(hier_result.n_outer_iterations),
        "success": bool(hier_result.success),
        "fun": getattr(hier_result, "fun", None),  # the layer's objective, for eligibility
    }


def fit_heterodyne_stratified_least_squares(
    *,
    model: Any,
    c2: np.ndarray,
    phi: np.ndarray,
    config: Any,
    weights: np.ndarray | None,
    target_chunk_size: int = 100_000,
    shuffle: bool = True,
    use_index_based: bool = True,
    check_memory_safety: bool = True,
    anti_degeneracy_dict: dict | None = None,
) -> Any:
    """Mode-aware heterodyne stratified-LS solve. Returns OptimizationResult.

    Resolves the effective per-angle mode (``constant`` / ``averaged`` /
    ``individual``) via :func:`_resolve_effective_mode`, computes the
    mode-appropriate scaling-head seed from per-angle quantiles, and runs a
    single joint pointwise least-squares solve. The objective equals the
    in-memory joint fit for the same mode; the only behavioral change is the
    optional seed-42 reorder/shuffle of the flat point support
    (objective-invariant — reordering residual elements does not change the sum
    of squares).

    All three resolved modes (``constant`` / ``averaged`` / ``individual``) are
    supported here. ``averaged`` / ``individual`` use the JOINT objective,
    objective-consistent with the in-memory ``_fit_joint_multi_phi`` path
    (explicit ``individual`` is a JOINT fit, not sequential;
    ``_aggregate_individual_results`` is only the ``config is None``/single-angle
    fallback). ``constant`` freezes the per-angle scaling from quantiles and
    solves physics-only (n_scaling = 0). The dispatch gate in ``__init__.py``
    routes all three here and additionally wraps this driver in a best-effort
    try/except that falls through to the in-memory joint fit.

    Parameters
    ----------
    use_index_based :
        Threaded into ``compute_stratification_diagnostics`` and
        ``estimate_stratification_memory``. Heterodyne is structurally
        index-based (the pointwise kernel addresses a flat support by integer
        index), so the value is informational — but it is sourced from config,
        not a literal, so the recorded diagnostic reflects the user's setting.
    check_memory_safety :
        When True, the memory estimate's ``is_safe`` flag is consulted and a
        warning is logged if the projected peak exceeds the safe fraction of
        RAM. Best-effort and non-fatal. When False, the estimate is still
        computed for diagnostics but the safety warning is suppressed.
    anti_degeneracy_dict :
        Raw nested ``anti_degeneracy`` YAML block, threaded from dispatch for
        laminar-parity controller banners; ``None`` disables the banner
        side-effect.
    """
    from xpcsjax.optimization.nlsq import heterodyne_logging as _hlog
    from xpcsjax.optimization.nlsq.heterodyne_adapter import NLSQAdapter
    from xpcsjax.optimization.nlsq.heterodyne_core import _resolve_effective_mode
    from xpcsjax.optimization.nlsq.heterodyne_data_prep import far_lag_noise_variance

    # The stratified engine indexes per-angle scaling by SORTED phi. For
    # ``individual`` mode with non-ascending phi, solve on sorted data and restore
    # the caller's angle order afterwards (see restore_input_angle_order).
    from xpcsjax.optimization.nlsq.heterodyne_result_builder import (
        build_hybrid_streaming_result,
        restore_input_angle_order,
        sorted_angle_inputs,
    )
    from xpcsjax.optimization.nlsq.heterodyne_stratified_data import (
        build_heterodyne_stratified_data,
    )
    from xpcsjax.optimization.nlsq.parameter_utils import (
        compute_quantile_per_angle_scaling,
    )

    _sorted = (
        sorted_angle_inputs(c2, phi, weights)
        if _resolve_effective_mode(config, len(np.unique(phi))) == "individual"
        else None
    )
    if _sorted is not None:
        _order, _c2_s, _phi_s, _w_s = _sorted
        return restore_input_angle_order(
            fit_heterodyne_stratified_least_squares(
                model=model,
                c2=_c2_s,
                phi=_phi_s,
                config=config,
                weights=_w_s,
                target_chunk_size=target_chunk_size,
                shuffle=shuffle,
                use_index_based=use_index_based,
                check_memory_safety=check_memory_safety,
                anti_degeneracy_dict=anti_degeneracy_dict,
            ),
            _order,
        )

    strat = build_heterodyne_stratified_data(model, c2, phi, weights)
    n_phi = len(phi)
    # Deduplicated angle count -- same set-dedup semantics
    # ``build_heterodyne_pointwise_model`` uses to build ``meta["phi_unique"]``
    # later. Mode resolution must key off the number of DISTINCT angles: with
    # duplicate phi values, the raw ``n_phi`` can cross the
    # ``constant_scaling_threshold`` when the true unique count does not,
    # silently selecting ``averaged`` instead of ``individual`` (or vice
    # versa) for the whole fit.
    n_phi_dedup_early = len(np.unique(phi))
    mode = _resolve_effective_mode(config, n_phi_dedup_early)

    # Defensive scope gate (belt-and-suspenders for the dispatch gate in
    # __init__.py): ``constant``, ``averaged``, and ``individual`` all run on the
    # stratified-LS path. ``averaged`` / ``individual`` use the JOINT
    # stratified-LS objective, consistent with the in-memory
    # ``_fit_joint_multi_phi`` path (explicit ``individual`` is a joint fit;
    # ``_aggregate_individual_results`` is only the config-is-None /
    # single-angle fallback and never resolves here). ``constant`` freezes the
    # per-angle scaling from quantiles and solves physics-only (n_scaling=0).
    if mode not in ("constant", "averaged", "individual"):
        raise NotImplementedError(
            f"stratified-LS supports per_angle_mode in "
            f"('constant', 'averaged', 'individual'); "
            f"got resolved mode={mode!r} (this mode is not handled by the engine)"
        )

    # Laminar-parity narration: announce the path + physical parameter block
    # before the (multi-minute) solve so the two_component log is not silent.
    n_physics_pre = int(model.param_manager.n_varying)
    _hlog.log_stratified_path_activated(int(np.asarray(c2).size))
    _hlog.log_physical_parameters("two_component", list(model.param_manager.varying_names))
    # Laminar-parity: instantiate the shared controller so the heterodyne ≥1M
    # stratified-LS log gains the same Layer 2/3/4 + mode banners laminar emits.
    # Purely for banner/diagnostic-surface parity — numerics below are unchanged.
    # The flat ``hierarchical_active`` / ``regularization_active`` markers stay
    # ``False`` (nothing is executed here); the controller's ``get_diagnostics()``
    # is captured and threaded into ``info["anti_degeneracy"]`` so the public
    # result surfaces the same ``controller_diagnostics`` key laminar emits on
    # its stratified-LS path.  ``None`` on best-effort failure → no key emitted.
    ad_controller = _emit_anti_degeneracy_parity_banners(
        anti_degeneracy_dict=anti_degeneracy_dict,
        phi_deg=np.asarray(phi),
        n_physical=n_physics_pre,
    )

    # Config-resolved scaling bounds. Needed HERE (not just at the p0 clip
    # below) because ``constant`` mode freezes these quantile estimates as the
    # model's fixed scaling — n_scaling == 0, so the optimizer never sees them
    # and the p0 clip cannot bound them.
    #
    # This call is unconditional (all three modes), not constant-only — that's
    # intentional, not an accidental widening. For an angle with enough data,
    # compute_quantile_per_angle_scaling's internal clip to (contrast_bounds,
    # offset_bounds) followed by averaged/individual's later p0 clip to the
    # SAME config bounds is a no-op double-clip (clip(clip(x, wide), narrow) ==
    # clip(x, narrow) whenever narrow ⊆ wide) — so the final p0 for a
    # well-populated angle is unchanged by this line for those two modes.
    # The only place it changes anything for averaged/individual is the
    # <100-point/non-finite fallback, which now centers on the config bounds'
    # midpoint instead of the generic (0,1)/(0.5,1.5) default's midpoint —
    # previously that generic-default midpoint could itself land outside a
    # narrow custom ``parameter_space.bounds`` and get shoved to an edge by
    # the later clip, a worse starting point than the bounds' center.
    _cb, _ob = model.param_manager.get_bounds_as_tuples(["contrast", "offset"])
    # A masked pixel (non-finite / non-positive sigma) is not an observation;
    # sigma=None (unweighted) keeps observed=None so those fits are unchanged.
    _observed = None
    if strat.sigma is not None:
        _sig_flat = np.asarray(strat.sigma, dtype=np.float64).reshape(-1)
        _observed = np.isfinite(_sig_flat) & (_sig_flat > 0)
    contrast_pa, offset_pa = compute_quantile_per_angle_scaling(
        strat, contrast_bounds=_cb, offset_bounds=_ob, observed=_observed
    )
    contrast_pa = np.asarray(contrast_pa, dtype=np.float64)
    offset_pa = np.asarray(offset_pa, dtype=np.float64)
    _hlog.log_quantile_scaling(contrast_pa, offset_pa)

    # Equal bounds hold a scaling value: it is never a solver parameter and its uncertainty is 0.
    _hold_c, _hold_o = float(_cb[0]) == float(_cb[1]), float(_ob[0]) == float(_ob[1])
    if _hold_c:
        contrast_pa = np.full_like(contrast_pa, float(_cb[0]))
    if _hold_o:
        offset_pa = np.full_like(offset_pa, float(_ob[0]))

    frozen: tuple[np.ndarray, np.ndarray] | None = None
    if mode == "constant":
        # Frozen per-angle scaling from the quantile estimator; the optimizer
        # solves physics-only (n_scaling = 0, empty scaling head).
        init_scaling = np.zeros((0,), dtype=np.float64)
        frozen = (contrast_pa, offset_pa)
        scaling_names = []
    elif mode == "averaged":
        init_scaling = np.array(
            [float(np.nanmean(contrast_pa)), float(np.nanmean(offset_pa))],
            dtype=np.float64,
        )
        scaling_names = ["contrast", "offset"]
    else:  # mode == "individual" — guaranteed by the scope gate above
        # Per-angle seed: contrast block then offset block, matching
        # make_scaling_expander("individual")'s layout (s[:n_phi], s[n_phi:2*n_phi]).
        init_scaling = np.concatenate([contrast_pa, offset_pa]).astype(np.float64)
        # ``contrast_pa``/``offset_pa`` come from ``compute_quantile_per_angle_scaling``,
        # which deduplicates phi internally — their length is the DEDUPLICATED
        # angle count, not the raw (possibly duplicate-containing) ``n_phi`` from
        # ``len(phi)`` above. Build the labels from that same deduplicated length
        # so ``scaling_names`` always matches the actual scaling vector.
        n_phi_scaling = len(contrast_pa)
        scaling_names = [f"contrast_angle_{i}" for i in range(n_phi_scaling)] + [
            f"offset_angle_{i}" for i in range(n_phi_scaling)
        ]

    _hlog.log_effective_mode(
        mode,
        n_phi=n_phi,
        n_physics=n_physics_pre,
        n_scaling=len(init_scaling),
        threshold=int(getattr(config, "constant_scaling_threshold", 3)),
    )

    # Build the residual once (native order) to obtain the FILTERED flat support
    # (off-diagonal AND t>0 — strat.phi_flat is the full N_total grid including
    # the diagonal/t=0 boundary, so a perm over it would not index the residual
    # support). The stratification/shuffle perm is then built over that filtered
    # support and re-applied by a second build. The reorder is objective-
    # invariant (it only permutes residual elements).
    # only x_data0 is used (to derive the filtered-support perm)
    _rfn0, x_data0, _y0, _p00, _meta0 = build_joint_pointwise_residual(
        model=model,
        stratified_data=strat,
        per_angle_mode=mode,
        init_scaling=init_scaling,
        frozen=frozen,
    )
    # Stratify on the integer phi-index column directly (identity, not float
    # value) — robust regardless of how create_angle_stratified_indices bins.
    phi_idx_filtered = np.asarray(x_data0[:, 0], dtype=np.int64).astype(np.float64)
    _t0_strat = time.perf_counter()
    perm, chunk_sizes = reorder_for_stratification(
        phi_idx_filtered,
        target_chunk_size,
        shuffle=shuffle,
    )
    _execution_time_ms = (time.perf_counter() - _t0_strat) * 1000.0
    # Support-ordering contract: ``perm`` is a permutation of the FILTERED captured
    # support (``x_data0[:, 0]``). If a future builder change reorders or resizes
    # that support, this guard fails loudly instead of silently mis-indexing the
    # residual via a length-mismatched permutation.
    if len(perm) != x_data0.shape[0]:
        raise RuntimeError(
            f"stratification perm length ({len(perm)}) != filtered support length "
            f"({x_data0.shape[0]}); the builder's flat-support ordering changed"
        )
    # Release the throwaway build (device arrays + jitted closure) before the second
    # full build and the solve; only the permutation is needed from here on.
    del _rfn0, x_data0, _y0, _p00, _meta0
    residual_fn, x_data, y_data, p0_full, meta = build_joint_pointwise_residual(
        model=model,
        stratified_data=strat,
        per_angle_mode=mode,
        init_scaling=init_scaling,
        frozen=frozen,
        perm=perm,
    )
    # The reordered build must produce the SAME support length perm was derived
    # against — otherwise ``x_data = x_data0[perm]`` (inside the builder) would have
    # indexed a differently-sized array.
    if len(perm) != x_data.shape[0]:
        raise RuntimeError(
            f"stratification perm length ({len(perm)}) != rebuilt support length "
            f"({x_data.shape[0]}); native and permuted builds disagree on support size"
        )

    n_scaling = int(meta["n_scaling"])
    # Deduplicated angle count (``meta["n_phi"]`` from the stratified-data
    # builder), NOT the raw ``n_phi = len(phi)`` above. The joint
    # ``[scaling | physics]`` vector is sized off the dedup count
    # (``n_scaling == 2 * n_phi_dedup`` for individual mode) — feeding the raw
    # count into the L2/L3 escape below indexes past the true vector length
    # whenever duplicate phi values collapse into fewer unique angles.
    n_phi_dedup = int(meta["n_phi"])
    if n_phi_dedup != n_phi_dedup_early:
        raise RuntimeError(
            f"deduplicated angle count drifted between the early estimate "
            f"({n_phi_dedup_early}, from np.unique(phi)) and the stratified-data "
            f"builder's meta['n_phi'] ({n_phi_dedup}); mode resolution above used "
            "the early value -- investigate before trusting this fit"
        )
    lower_phys, upper_phys = model.param_manager.get_bounds()
    # Scaling-head bounds come from the config-resolved ParameterManager, like
    # every sibling solver (`_build_joint_problem`, the engine route's
    # `_scaling_first_bounds`). A literal [0, +inf) here ignored
    # `parameter_space.bounds` / the registry contrast (0,1) & offset (0.5,1.5),
    # letting this path alone fit an unphysical contrast > 1.
    # constant -> n_scaling=0 (empty blocks); layout is [contrast | offset].
    _n_c = n_scaling // 2
    _n_o = n_scaling - _n_c
    scaling_lower = np.concatenate(
        [np.full(_n_c, _cb[0], dtype=np.float64), np.full(_n_o, _ob[0], dtype=np.float64)]
    )
    scaling_upper = np.concatenate(
        [np.full(_n_c, _cb[1], dtype=np.float64), np.full(_n_o, _ob[1], dtype=np.float64)]
    )
    # Canonical scaling-first: [scaling | physics].
    lower = np.concatenate([scaling_lower, np.asarray(lower_phys, np.float64)])
    upper = np.concatenate([scaling_upper, np.asarray(upper_phys, np.float64)])
    # The quantile seed is clipped to the REGISTRY contrast/offset bounds; a
    # config that narrows them further would otherwise make x0 infeasible and
    # abort the solve.
    if n_scaling:
        p0_full[:n_scaling] = np.clip(p0_full[:n_scaling], scaling_lower, scaling_upper)
    # Physics tail: clip config-supplied initial values to bounds too, mirroring
    # ``_build_joint_problem``/``_fit_joint_averaged_multi_phi``. Without this a
    # stale/out-of-bounds ``initial_parameters`` value (e.g. a warm-start copied
    # from a prior fit round under looser bounds) starts the solve infeasible and
    # can silently zero a parameter's gradient (e.g. alpha far outside its bounds
    # makes t**alpha underflow), tripping the pre-solve gradient sanity check.
    p0_full[n_scaling:] = np.clip(p0_full[n_scaling:], lower_phys, upper_phys)

    # Full joint parameter-name list ([scaling | physics]) — used both for the
    # adapter and (Fix 4) threaded to the result builder so the diagnostics
    # ``parameter_names`` align 1:1 with the full popt length.
    joint_param_names = [*scaling_names, *model.param_manager.varying_names]

    # Held scaling slots (equal bounds) leave the solver vector: the solver sees only the free
    # entries and every held value is put back around the residual and into the result. The
    # head is [contrast x n_blk | offset x n_blk] with n_blk = n_phi (individual) or 1 (averaged).
    _n_blk = n_scaling // 2
    vec_free = np.ones(p0_full.size, dtype=bool)
    vec_free[:_n_blk] = not _hold_c
    vec_free[_n_blk:n_scaling] = not _hold_o
    _any_held = not bool(vec_free.all())
    _n_held_dof = n_phi_dedup * (int(_hold_c) + int(_hold_o)) if n_scaling else 0
    if _any_held:
        _free_idx = jnp.asarray(np.where(vec_free)[0])
        _template = jnp.asarray(p0_full)

        @jax.jit
        def _reduced_residual(x_free: jnp.ndarray) -> jnp.ndarray:
            return residual_fn(_template.at[_free_idx].set(x_free))  # type: ignore[arg-type]

        def _expand(x_free: np.ndarray) -> np.ndarray:
            full = np.array(p0_full, dtype=np.float64)
            full[vec_free] = np.asarray(x_free, dtype=np.float64)
            return full

        def _expand_cov(cov_free: np.ndarray) -> np.ndarray:
            full = np.zeros((p0_full.size, p0_full.size), dtype=np.float64)
            full[np.ix_(vec_free, vec_free)] = cov_free
            return full

    _solver_residual: Callable[..., Any] = _reduced_residual if _any_held else residual_fn
    _free_names = [n for n, keep in zip(joint_param_names, vec_free, strict=True) if keep]
    adapter = NLSQAdapter(parameter_names=_free_names if _any_held else joint_param_names)
    _solve_config = config
    if _any_held and isinstance(config.x_scale, (np.ndarray, list, tuple)):
        # A numeric x_scale is per joint slot: cut it like the seed and the bounds.
        if np.size(config.x_scale) == vec_free.size:
            _solve_config = dataclasses.replace(
                config, x_scale=np.asarray(config.x_scale, dtype=np.float64)[vec_free]
            )

    # Gradient sanity check (laminar-parity, pre-solve diagnostic). Mirrors the
    # homodyne/laminar ``fit_with_stratified_least_squares`` block: perturb the
    # first PHYSICAL parameter by 1% and verify the summed residual delta is
    # non-negligible, catching a dead-gradient init before the multi-minute solve.
    # Heterodyne's joint vector is now canonical SCALING-FIRST
    # (``[scaling | physics]``, Phase 3), so the first physical parameter sits at
    # index ``n_scaling`` (matching laminar's scaling-first layout). Strictly
    # diagnostic: a degenerate gradient raises (mirroring laminar) so the fit
    # fails loudly rather than burning a no-op solve; any other residual-eval
    # error is downgraded to a warning and the solve proceeds. Cost is two evals
    # of the (otherwise-needed) compiled residual function.
    _grad_threshold = 1e-10
    n_physics = len(model.param_manager.varying_names)
    try:
        residuals_0 = np.asarray(residual_fn(p0_full), dtype=np.float64)
        phys_idx = n_scaling  # scaling-first: first physical parameter follows the scaling head
        params_test = np.array(p0_full, dtype=np.float64, copy=True)
        if n_physics > 0 and params_test[phys_idx] != 0.0:
            params_test[phys_idx] *= 1.01  # 1% perturbation
        else:
            # First physical param is exactly 0 (or no physics block) -- additive
            # fallback so the perturbation is never a silent no-op.
            params_test[phys_idx] += 0.01
        residuals_1 = np.asarray(residual_fn(params_test), dtype=np.float64)
        gradient_estimate = float(np.abs(np.sum(residuals_1 - residuals_0)))
        if gradient_estimate < _grad_threshold:
            # The first physical parameter alone can be insensitive at a legal
            # start (e.g. a zero fraction); only a start where NO parameter moves
            # the residuals is unfittable. Mirrors laminar's stratified_ls.
            for idx in range(len(p0_full)):
                params_test = np.array(p0_full, dtype=np.float64, copy=True)
                params_test[idx] = params_test[idx] * 1.01 + 1e-6
                gradient_estimate = float(
                    np.abs(
                        np.sum(np.asarray(residual_fn(params_test), dtype=np.float64) - residuals_0)
                    )
                )
                if gradient_estimate >= _grad_threshold:
                    phys_idx = idx
                    break
        _grad_passed = gradient_estimate >= _grad_threshold
        _hlog.log_gradient_sanity_check(
            residuals_0=residuals_0,
            gradient_estimate=gradient_estimate,
            phys_idx=phys_idx,
            passed=_grad_passed,
            n_params=int(p0_full.size),
            n_physics=n_physics,
            n_scaling=n_scaling,
            threshold=_grad_threshold,
        )
        if not _grad_passed:
            raise ValueError(
                f"Gradient sanity check FAILED: gradient ~{gradient_estimate:.2e} "
                f"(expected > {_grad_threshold:.0e}). Optimization cannot proceed "
                "with zero gradients."
            )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        if "Gradient sanity check FAILED" in str(exc):
            raise  # Re-raise our custom error -- a degenerate init must fail loudly.
        from xpcsjax.utils.logging import get_logger

        _glog = get_logger(__name__)
        _glog.warning("Gradient sanity check encountered error: %s", exc)
        _glog.warning("Proceeding with optimization, but this may fail")

    _hlog.log_fit_start(int(p0_full.size), int(meta["n_data_points"]), n_chunks=len(chunk_sizes))

    # Memory pre-check: the baseline solve below needs a dense
    # (n_data_points x n_joint_params) Jacobian. n_joint_params includes the
    # per-angle scaling tail (n_scaling) on top of the physical parameters --
    # e.g. 60 params x 23M points needs ~67 GB, which reliably exceeds a
    # 41 GB budget and is guaranteed to OOM inside nlsq's trf solve (observed:
    # a single dispatch attempted a 114 GB allocation). Earlier dispatch gates
    # (e.g. the hybrid-streaming check in __init__.py) size this off physical
    # params only and miss the scaling tail, so this is the first point where
    # the true joint parameter count is known. When the Layer-2 hierarchical
    # escape below can pick up from p0_full, skip the doomed attempt (and its
    # scary XLA OOM log) instead of burning the allocation first -- this is
    # the SAME outcome the OOM path already falls through to today
    # (build_failed_result sets .parameters = initial_params).
    _execute_layers_on = bool(getattr(config, "execute_layers", False))
    _enable_hier = bool(getattr(config, "enable_hierarchical", False))
    _use_constant = mode == "averaged"
    _hier_can_rescue = (
        _execute_layers_on
        and _enable_hier
        and n_scaling > 0
        and not _use_constant
        and not _any_held
    )
    _mem_decision = select_nlsq_strategy(int(meta["n_data_points"]), int(p0_full.size))
    if _hier_can_rescue and _mem_decision.strategy is not NLSQStrategy.STANDARD:
        from xpcsjax.utils.logging import get_logger as _get_mem_logger

        _get_mem_logger(__name__).info(
            "Skipping the dense joint baseline solve (est. %.1f GB > %.1f GB budget for "
            "%d points x %d params); starting Layer-2 hierarchical optimization from the "
            "quantile-seeded initial parameters instead.",
            _mem_decision.peak_memory_gb,
            _mem_decision.threshold_gb,
            int(meta["n_data_points"]),
            int(p0_full.size),
        )
        fit = build_failed_result(
            parameter_names=joint_param_names,
            message=(
                f"Baseline dense joint solve skipped: estimated peak "
                f"{_mem_decision.peak_memory_gb:.1f} GB exceeds the "
                f"{_mem_decision.threshold_gb:.1f} GB budget; deferring to the "
                "Layer-2 hierarchical escape."
            ),
            initial_params=p0_full,
        )
    else:
        fit = adapter.fit(
            # residual_fn returns a jnp Array; NLSQAdapter types its residual as
            # numpy-returning. JAX arrays are numpy-compatible at runtime, so this is
            # a typing-only impedance at the JAX/numpy boundary.
            residual_fn=_solver_residual,  # type: ignore[arg-type]
            initial_params=p0_full[vec_free],
            bounds=(lower[vec_free], upper[vec_free]),
            config=_solve_config,
        )

    popt = np.asarray(fit.parameters, dtype=np.float64)
    if _any_held and popt.size == int(vec_free.sum()):
        popt = _expand(popt)

    # Post-solve bounds clip (parity with laminar strategies/stratified_ls.py).
    # ``trf`` already respects bounds, so in the normal case popt is already
    # in-bounds and this block is a no-op (ssr/chi2/popt byte-identical).
    # When the solver returns a marginally out-of-bounds value (floating-point
    # edge at a boundary), clipping it in is the correct behaviour and must
    # happen BEFORE the residual recompute so that ssr/chi2/covariance are all
    # derived from the clipped vector.
    _bounds_log = None  # lazy-init — avoids import cost in the normal (no-op) path
    _bounds_violated = False
    for _i in range(popt.size):
        _orig = float(popt[_i])
        if _orig < float(lower[_i]) or _orig > float(upper[_i]):
            popt[_i] = np.clip(_orig, float(lower[_i]), float(upper[_i]))
            _bounds_violated = True
            if _bounds_log is None:
                from xpcsjax.utils.logging import get_logger as _get_logger

                _bounds_log = _get_logger(__name__)
            _pname = joint_param_names[_i] if _i < len(joint_param_names) else f"param_{_i}"
            _bounds_log.warning(
                "Parameter '%s' violated bounds: %.6e not in [%.6e, %.6e]",
                _pname,
                _orig,
                float(lower[_i]),
                float(upper[_i]),
            )
            _bounds_log.warning("    Clipped to: %.6e (bounds enforced)", float(popt[_i]))
    if _bounds_violated:
        if _bounds_log is None:
            from xpcsjax.utils.logging import get_logger as _get_logger

            _bounds_log = _get_logger(__name__)
        _bounds_log.warning("=" * 80)
        _bounds_log.warning("BOUNDS VIOLATION DETECTED")
        _bounds_log.warning("=" * 80)
        _bounds_log.warning("One or more parameters violated physical bounds.")
        _bounds_log.warning("Parameters have been clipped to valid ranges.")

    # ------------------------------------------------------------------
    # Gated L2/L3 numeric execution (Phase 3, ``execute_layers``).
    # ------------------------------------------------------------------
    # Default OFF: the single baseline solve above IS the result and the honest
    # ``hierarchical_active`` / ``regularization_active`` markers stay False
    # (byte-identical to the pre-Phase-3 path). When ``execute_layers`` is True
    # AND a layer is configured (``enable_hierarchical`` for L2, or
    # ``regularization_mode != "none"`` for L3 — ``regularization.enable: false``
    # forces it to "none"), the layer runs on the SEED (not the baseline) and its
    # result is kept only if the data-only SSR is no worse than
    # the baseline by more than ``tol`` (keep-better). Penalty rows shape the
    # optimizer search only — the reported chi^2 is recomputed from the data-only
    # residual below, so the objective is never contaminated.
    hierarchical_active = False
    regularization_active = False
    _invalidate_adapter_cov = False
    # An accepted regularized layer fit under a robust loss has no covariance estimator.
    _regularized_cov_unknown = False
    # True when the reported covariance is NOT a real estimate (all-NaN); surfaced
    # as ``covariance_is_placeholder`` so the result builder / users can tell
    # "uncertainties unavailable" from a genuine estimate.
    _cov_placeholder = False
    # Metadata for an accepted layer candidate so the reported convergence /
    # iterations / status reflect the LAYER that produced popt, not the stale
    # baseline adapter fit (Fix 3). None on the default / rejected / flag-off path.
    _layer_outcome: dict[str, Any] | None = None
    execute_layers_on = bool(getattr(config, "execute_layers", False))
    execute_layers_status = "off"
    _t_layers = time.perf_counter()

    if execute_layers_on and _any_held:
        # L2 assumes the full per-angle layout and L3 penalises per-angle spread; neither is
        # defined with a head slot held, so the single baseline solve is the result.
        execute_layers_status = "skipped_held_scaling"
    elif execute_layers_on:
        from xpcsjax.utils.logging import get_logger as _get_el_logger

        _el_log = _get_el_logger(__name__)
        _keep_tol = 1e-3
        # Candidates are judged by the configured loss's cost over the data rows
        # (plain SSR under ``linear``), not by the sum of squares.
        _loss = str(config.loss)
        from xpcsjax.optimization.nlsq.heterodyne_adapter import flagged_ineligible

        # A solve the adapter rejected ranks last: any eligible candidate replaces it. Under a
        # robust loss the incumbent follows data_cost's rules (a skipped baseline's seed is
        # unflagged), like the challenger below.
        ssr_baseline = (
            host_cost(residual_fn(popt), _loss)
            if _loss == "linear"
            else np.inf
            if flagged_ineligible(fit)
            else data_cost(popt, None, lambda p: np.asarray(residual_fn(p)), _loss)
        )
        reg_mode = str(getattr(config, "regularization_mode", "none"))
        l3_configured = (
            (reg_mode != "none") and (n_scaling > 0) and (mode in ("averaged", "individual"))
        )
        enable_hier = bool(getattr(config, "enable_hierarchical", False))
        use_constant = mode == "averaged"

        # L3 rides inside the L2 scalar loss (individual) as an SSE-scale
        # per-angle-CV penalty; ``None`` disables it. The L3-only branch below uses
        # the same per-angle reconstruction as row-append penalties; averaged L3 is
        # degenerate-zero.
        _l3_lambda = (
            float(getattr(config, "group_variance_lambda", 0.01))
            if (l3_configured and not use_constant)
            else None
        )
        # Config-derived iteration / tolerance budget for the (expensive)
        # hierarchical escape (Fix 2). At ≥1 M points each inner pass materialises
        # the full prediction, so the escape is costly (measured ~3.5x baseline
        # wall-time on C044). Two affordability levers, both safe because the
        # keep-better guard protects quality (fewer iterations only risk a
        # *rejected* — never a *worse* — escape):
        #   * outer: ``hierarchical_max_outer_iterations`` defaults to 20 on the
        #     heterodyne config (tuned for the in-memory path); 20 full-≥1M outer
        #     passes are prohibitive, so the escape CAPS it at ``_ESCAPE_MAX_OUTER``.
        #     Lower it further in config for an even cheaper escape.
        #   * inner: the per-angle / physical inner caps fall back to low defaults
        #     (cheaper than the in-memory 100/50) but honour the config fields if
        #     present (forward-compatible with the laminar controller path).
        _ESCAPE_MAX_OUTER = 5
        _hier_cfg = {
            "max_outer_iterations": min(
                int(getattr(config, "hierarchical_max_outer_iterations", _ESCAPE_MAX_OUTER)),
                _ESCAPE_MAX_OUTER,
            ),
            "outer_tolerance": float(getattr(config, "hierarchical_outer_tolerance", 1e-6)),
            "physical_max_iterations": int(
                getattr(config, "hierarchical_physical_max_iterations", 30)
            ),
            "per_angle_max_iterations": int(
                getattr(config, "hierarchical_per_angle_max_iterations", 20)
            ),
        }

        if enable_hier and n_scaling > 0 and not use_constant:
            try:
                candidate = _run_hierarchical_layers(
                    residual_fn=residual_fn,
                    p0_start=popt,  # refine/escape from the baseline, not the raw seed
                    lower=lower,
                    upper=upper,
                    n_physics=n_physics,
                    n_scaling=n_scaling,
                    n_phi=n_phi_dedup,
                    mode=mode,
                    l3_lambda=_l3_lambda,
                    frozen=frozen,
                    hier_cfg=_hier_cfg,
                    loss=_loss,
                )
                cand_popt = np.clip(np.asarray(candidate["popt"], dtype=np.float64), lower, upper)
                cand_ssr = layer_candidate_cost(
                    host_cost(residual_fn(cand_popt), _loss)
                    if _loss == "linear"
                    else data_cost(  # chi^2 overflow: inf
                        cand_popt, None, lambda p: np.asarray(residual_fn(p)), _loss
                    ),
                    candidate["popt"],
                    candidate.get("fun"),
                    _loss,
                )
                if keeps_candidate(cand_ssr, ssr_baseline, _keep_tol, _loss):
                    popt = cand_popt
                    hierarchical_active = True
                    regularization_active = bool(l3_configured)
                    # A regularized fit minimized a different objective than the one the
                    # covariance estimator describes (data rows only): unknown, not wrong.
                    _regularized_cov_unknown = _l3_lambda is not None and _loss != "linear"
                    # popt moved; the baseline adapter covariance is stale. Fall
                    # through to the host-jacfwd Gauss-Newton covariance at the
                    # L2 popt (same recompute the L3-only branch uses) instead of
                    # an identity placeholder.
                    _invalidate_adapter_cov = True
                    _layer_outcome = {
                        "kind": "L2_hierarchical",
                        "n_outer": int(candidate["n_outer"]),
                        "success": bool(candidate["success"]),
                    }
                    # Honest status: a kept-but-non-converged hierarchical run (SSR
                    # within tolerance yet solver did not meet outer_tolerance) is
                    # surfaced distinctly rather than silently labelled "executed".
                    execute_layers_status = (
                        "executed" if candidate["success"] else "executed_not_converged"
                    )
                    _el_log.info(
                        "execute_layers: L2 hierarchical ACCEPTED "
                        "(SSR %.6e <= baseline %.6e * (1 + %.0e), converged=%s, n_outer=%d).",
                        cand_ssr,
                        ssr_baseline,
                        _keep_tol,
                        bool(candidate["success"]),
                        int(candidate["n_outer"]),
                    )
                else:
                    execute_layers_status = "attempted_but_rejected"
                    _el_log.warning(
                        "execute_layers: L2 hierarchical REJECTED "
                        "(SSR %.6e > baseline %.6e * (1 + %.0e)); keeping baseline.",
                        cand_ssr,
                        ssr_baseline,
                        _keep_tol,
                    )
            except Exception as _exc:  # best-effort: a layer failure must never break the fit
                execute_layers_status = "attempted_but_rejected"
                _el_log.warning(
                    "execute_layers: L2 hierarchical raised (%s: %s); keeping baseline.",
                    type(_exc).__name__,
                    _exc,
                )
        elif l3_configured and use_constant:
            # Averaged: each group is a single scalar -> std == 0 -> the penalty
            # rows are identically zero (mirrors heterodyne_core's degenerate-CV
            # averaged path). L3 is configured-and-objectively-inert here: flag it
            # honestly without a wasteful re-solve (the objective is unchanged, so
            # the baseline popt and SSR are already the L3 result).
            regularization_active = True
            execute_layers_status = "executed"
        elif l3_configured and not use_constant and n_scaling > 0:
            # L3-only (L2 disabled): augment the data residual with
            # ``sqrt(lambda) * CV`` penalty rows and re-solve — the row-append L3
            # of heterodyne_core's joint-reparam path (2451-2515 / plan step 8). The
            # penalty rows shape the least-squares search only; the reported chi^2
            # is recomputed from the data-only residual below, so the objective is
            # never contaminated. The baseline adapter covariance is invalidated
            # (popt moved) so covariance is recomputed (host jacfwd, data-only) at
            # the new popt.
            try:
                _lambda = float(getattr(config, "group_variance_lambda", 0.01))
                _sqrt_lambda = float(np.sqrt(max(_lambda, 0.0)))

                def _l3_augmented_residual(x: np.ndarray) -> jnp.ndarray:
                    r = residual_fn(x)
                    contrasts, offsets = _reconstruct_per_angle_scaling(
                        jnp.asarray(x),
                        mode=mode,
                        n_phi=n_phi_dedup,
                        frozen=frozen,
                    )
                    c_cv, o_cv = _per_angle_cv(contrasts, offsets)
                    penalty_rows = jnp.array(
                        [_sqrt_lambda * c_cv, _sqrt_lambda * o_cv], dtype=jnp.float64
                    )
                    return jnp.concatenate([r, penalty_rows])

                fit_l3 = adapter.fit(
                    residual_fn=_l3_augmented_residual,  # type: ignore[arg-type]
                    initial_params=popt,  # refine from the baseline, not the raw seed
                    bounds=(lower, upper),
                    config=config,
                )
                cand_popt = np.clip(np.asarray(fit_l3.parameters, dtype=np.float64), lower, upper)
                cand_ssr = (
                    np.inf
                    if _loss != "linear" and flagged_ineligible(fit_l3)
                    else host_cost(residual_fn(cand_popt), _loss)
                )
                if keeps_candidate(cand_ssr, ssr_baseline, _keep_tol, _loss):
                    popt = cand_popt
                    regularization_active = True
                    _invalidate_adapter_cov = True  # popt moved; baseline cov stale
                    _regularized_cov_unknown = _loss != "linear"  # penalty rows were solved
                    _layer_outcome = {
                        "kind": "L3_row_append",
                        "n_outer": int(getattr(fit_l3, "n_iterations", 0) or 0),
                        "success": bool(getattr(fit_l3, "success", True)),
                    }
                    execute_layers_status = (
                        "executed" if _layer_outcome["success"] else "executed_not_converged"
                    )
                    _el_log.info(
                        "execute_layers: L3 row-append ACCEPTED "
                        "(SSR %.6e <= baseline %.6e * (1 + %.0e), converged=%s).",
                        cand_ssr,
                        ssr_baseline,
                        _keep_tol,
                        _layer_outcome["success"],
                    )
                else:
                    execute_layers_status = "attempted_but_rejected"
                    _el_log.warning(
                        "execute_layers: L3 row-append REJECTED "
                        "(SSR %.6e > baseline %.6e * (1 + %.0e)); keeping baseline.",
                        cand_ssr,
                        ssr_baseline,
                        _keep_tol,
                    )
            except Exception as _exc:  # best-effort: a layer failure must never break the fit
                execute_layers_status = "attempted_but_rejected"
                _el_log.warning(
                    "execute_layers: L3 row-append raised (%s: %s); keeping baseline.",
                    type(_exc).__name__,
                    _exc,
                )
        else:
            execute_layers_status = "no_layers_configured"
    # Layer solve time (accepted or rejected) is part of the fit's wall time; 0 when off.
    _layers_wall = (time.perf_counter() - _t_layers) if execute_layers_on else 0.0

    # The baseline adapter covariance is valid only when popt is still the
    # baseline solve. The L3-only row-append branch moves popt, so it invalidates
    # the adapter covariance and forces the host-jacfwd (data-only) recompute at
    # the new popt. The L2 branch uses the identity placeholder instead.
    # A placeholder adapter covariance (singular / absent nlsq pcov, all-NaN +
    # ``covariance_is_placeholder``) is treated like an absent one: fall
    # through to the strict host recompute at popt rather than passing NaN on.
    _adapter_cov_is_placeholder = bool((fit.metadata or {}).get("covariance_is_placeholder", False))
    _pcov_from_adapter = (
        np.asarray(fit.covariance, dtype=np.float64)
        if (
            fit.covariance is not None
            and not _invalidate_adapter_cov
            and not _adapter_cov_is_placeholder
        )
        else None
    )

    # SSR conservation: recompute the data-only residual at the solution and
    # decompose chi^2 by phi index. Mirrors the joint averaged path, which
    # reports ``chi_squared = sum(data_only_residual**2)`` rather than the
    # optimizer's robust-loss cost. We pass ``info["cost"] = 0.5 * SSR`` so the
    # builder's ``chi_squared = info["cost"] * 2`` recovers the exact SSR.
    final_residual = np.asarray(residual_fn(popt), dtype=np.float64)
    ssr = float(np.sum(final_residual**2))

    # Covariance: use the adapter's covariance when available; otherwise (an
    # accepted L2 / L3 candidate moved popt) compute a host-side Jacobian
    # covariance mirroring laminar's stratified-LS path
    # (strategies/stratified_ls.py lines ~691-710).  At ≥1 M points jacfwd
    # materialises a large (N × n_params) Jacobian, so every known failure mode
    # is caught and falls back to all-NaN (best-effort: a covariance failure must
    # never break the fit).
    #
    # ONE rule on every recompute branch (accepted L2 / L3 AND the plain
    # adapter-returned-no-covariance fallback), shared with every other
    # heterodyne path via covariance.py: the estimator is the SAME
    # ``cost / (n − p) · (JᵀJ)⁻¹`` nlsq's ``curve_fit`` reports, with the
    # residual/Jacobian robust-scaled on ``config.loss`` exactly as nlsq scales
    # them (so an accepted-layer popt and an adapter popt are judged by the same
    # estimator). A rank-deficient Jacobian is judged as on the adapter path:
    # the pseudo-inverse only when the f0/f2 pair is its one dependency (those
    # two sigmas are labelled not identifiable); any other dependency leaves NaN
    # for the parameters in the null space only (``rank_deficient_covariance``),
    # and the placeholder flag is set only when no parameter is measured. A
    # singular ``JᵀJ`` or a non-finite / non-positive diagonal is a failure →
    # all-NaN + ``covariance_is_placeholder``. A bounded accepted-layer popt need not be an
    # interior stationary point, so that case is expected there.
    # The dense-J recompute is also skipped up-front (same all-NaN outcome) when
    # it would exceed the memory budget — the same ``select_nlsq_strategy``
    # threshold that gated the baseline solve — rather than risk an OOM after a
    # successful solve. This deliberately trades uncertainties for the fit on
    # large-N fits; the parameters are unaffected.
    # Zero-weight rows (sigma = inf) are in the residual but are not observations.
    _n_obs = int(meta.get("n_contributing_points", meta["n_data_points"]))
    pcov: np.ndarray
    if _regularized_cov_unknown:
        # The accepted fit minimized the loss plus penalty rows; a covariance recomputed from
        # the data rows alone would describe a different objective. Unknown, not estimated.
        pcov = np.full((int(popt.size), int(popt.size)), np.nan)
        _cov_placeholder = True
    elif _pcov_from_adapter is not None:
        from xpcsjax.optimization.nlsq.heterodyne_data_prep import covariance_on_valid_rows

        pcov = covariance_on_valid_rows(
            _pcov_from_adapter,
            np.empty(0),
            n_rows_solver=int(meta["n_data_points"]),
            n_valid=_n_obs,
            n_params=int(vec_free.sum()),
        )[0]
        # Judged on the free block, before held zeros are put back. A NaN row and column
        # is one unidentified parameter; anything else non-finite or non-positive fails.
        _cov_placeholder = _cov_placeholder or finalize_covariance(pcov, pcov.shape[0])[2]
        if _any_held:
            pcov = _expand_cov(pcov)
    else:
        n_params = int(vec_free.sum())
        n_data = int(meta["n_data_points"])
        _dense_j_gb = n_data * n_params * 8 / 1e9
        try:
            from xpcsjax.utils.logging import get_logger as _get_logger

            _cov_log = _get_logger(__name__)
            if _n_obs != n_data and _n_obs <= n_params:
                raise ValueError(
                    f"{_n_obs} unmasked observations for {n_params} parameters: no data dof"
                )
            if _dense_j_gb > float(_mem_decision.threshold_gb):
                raise MemoryError(
                    f"dense Jacobian {_dense_j_gb:.1f} GB exceeds the "
                    f"{_mem_decision.threshold_gb:.1f} GB budget; skipping"
                )
            _cov_log.info(
                "Computing host Jacobian covariance (loss=%s, n_data=%d, n_params=%d).",
                config.loss,
                n_data,
                n_params,
            )
            # Column-blocked forward-mode Jacobian: byte-identical to
            # jax.jacfwd(residual_fn)(popt) but caps the live AD-tangent width at
            # _COV_JACFWD_COL_BLOCK instead of n_params, cutting the dominant
            # post-solve memory spike at >=1M points (see _chunked_jacfwd_dense).
            J = _chunked_jacfwd_dense(_solver_residual, popt[vec_free])
            pcov = gauss_newton_covariance(
                final_residual,
                J,
                n_valid=_n_obs,
                n_params=n_params,
                loss=str(config.loss),
                check_rank=True,
                pair=labelled_pair(_free_names),
            )
            del J
            _unidentified = unidentified_names(pcov, _free_names)
            if _unidentified:
                _cov_log.warning(
                    "Rank-deficient Jacobian: no uncertainty for the parameters in its "
                    "null space: %s.",
                    ", ".join(_unidentified),
                )
            if _any_held:
                pcov = _expand_cov(pcov)
        except (MemoryError, np.linalg.LinAlgError, ValueError, RuntimeError) as _exc:
            from xpcsjax.utils.logging import get_logger as _get_logger

            _get_logger(__name__).warning(
                "Jacobian covariance computation failed (%s: %s); "
                "returning all-NaN covariance matrix.",
                type(_exc).__name__,
                _exc,
            )
            pcov = np.full((int(popt.size), int(popt.size)), np.nan)
            _cov_placeholder = True

    phi_idx_flat = np.asarray(x_data[:, 0], dtype=np.int64)
    n_phi_meta = int(meta["n_phi"])
    chi2_per_angle = np.zeros(n_phi_meta, dtype=np.float64)
    np.add.at(chi2_per_angle, phi_idx_flat, final_residual**2)
    # Per-angle slots are in sorted-phi order but the result is labelled with the
    # caller's row-order phi; distinct angles map back with the inverse argsort.
    # Duplicate angles share a slot (labelled by np.unique(phi) below): left as is.
    _phi_rows = np.asarray(phi, dtype=np.float64)
    _slot_to_row = (
        np.argsort(np.argsort(_phi_rows, kind="stable"))
        if len(np.unique(_phi_rows)) == len(_phi_rows)
        else None
    )
    if _slot_to_row is not None:
        chi2_per_angle = chi2_per_angle[_slot_to_row]

    # Effective fit-outcome fields (Fix 3): when an execute_layers candidate was
    # accepted, popt came from the LAYER, so success / iterations / message must
    # describe that layer — not the stale baseline adapter fit. Otherwise these are
    # the baseline adapter's real outcome.
    _eff_message: str | None
    if _layer_outcome is not None:
        _eff_success = bool(_layer_outcome["success"])
        _eff_nit = int(_layer_outcome["n_outer"])
        _eff_message = (
            f"{_layer_outcome['kind']} accepted by keep-better guard "
            f"(converged={_layer_outcome['success']})"
        )
        _eff_reason = str(_layer_outcome["kind"])
        _eff_fevals = None
    else:
        _eff_success = bool(fit.success)
        _eff_nit = int(fit.n_iterations or 0)
        _eff_message = getattr(fit, "message", None)
        _eff_reason = str(getattr(fit, "convergence_reason", "") or "")
        _eff_fevals = getattr(fit, "n_function_evals", None)
    _eff_wall = float(fit.wall_time_seconds or 0.0) + _layers_wall

    # Laminar-parity OPTIMIZATION RESULTS block (reads the effective fit outcome).
    # ``initial_cost`` is omitted (None) to keep the stratified-LS path at ZERO
    # extra residual evaluations — the block then reports the final cost without a
    # cost-reduction percentage.
    _n_data = int(meta["n_data_points"])
    # Noise-normalized reduced chi^2 (targets ~1.0), mirroring the in-memory
    # averaged/individual joint paths. Raw SSR/dof collapses to MSE << 1 on
    # normalized C2 data and is not an interpretable goodness-of-fit. The far-lag
    # photon-noise variance is threaded to the result builder via ``sigma2_noise``
    # so the logged value and the OptimizationResult agree.
    _sigma2_noise = far_lag_noise_variance(c2)
    # Codex review: averaged popt is compressed [c_avg, o_avg, physics]; the
    # constrained model consumes the EXPANDED 2*n_phi + n_physics scaling DOF
    # (spec §5 decision 3), so the LOGGED reduced chi^2 must use the same expanded
    # DOF the OptimizationResult (build_hybrid_streaming_result) now uses — else the
    # logged value and the result disagree for averaged. constant freezes scaling
    # (n_scaling=0 -> n_physics); individual is already dense (== popt.size).
    _n_phys_meta = int(meta["n_physics"])
    _n_params_dof = _n_phys_meta if int(meta["n_scaling"]) == 0 else 2 * n_phi_meta + _n_phys_meta
    _n_params_dof -= _n_held_dof
    _n_dof = max(1, _n_obs - _n_params_dof)
    _reduced_chi2 = ssr / (_sigma2_noise * _n_dof) if _sigma2_noise > 1e-12 else ssr / _n_dof
    if _n_obs != int(meta["n_data_points"]) and _n_obs <= _n_params_dof:
        _reduced_chi2 = float("nan")  # masked down to no data dof (matches the result)
    _hlog.log_optimization_results(
        success=_eff_success,
        message=_eff_message,
        n_iterations=_eff_nit,
        initial_cost=None,
        final_cost=0.5 * ssr,
        wall_time=_eff_wall,
        function_evals=_eff_fevals,
    )

    # Compute stratification diagnostics and memory estimate.
    # phi_original and phi_stratified are the same length (phi_idx_filtered[perm]
    # is a permutation of phi_idx_filtered), so compute_stratification_diagnostics
    # sees matching arrays.
    phi_stratified = phi_idx_filtered[perm]
    strat_diag = compute_stratification_diagnostics(
        phi_original=phi_idx_filtered,
        phi_stratified=phi_stratified,
        execution_time_ms=_execution_time_ms,
        use_index_based=use_index_based,
        target_chunk_size=target_chunk_size,
        chunk_sizes=chunk_sizes,
    )
    _hlog.log_stratification_diagnostics(
        strat_diag, n_chunks=len(chunk_sizes), n_points=_n_data, n_phi=n_phi_meta
    )
    mem_estimate = estimate_stratification_memory(
        n_points=int(phi_idx_filtered.shape[0]),
        use_index_based=use_index_based,
    )
    # check_memory_safety: best-effort, non-fatal warning when the projected
    # peak exceeds the safe RAM fraction (estimate_stratification_memory sets
    # ``is_safe`` from psutil). When disabled, the estimate is still recorded in
    # diagnostics but the warning is suppressed.
    if check_memory_safety and not mem_estimate.get("is_safe", True):
        from xpcsjax.utils.logging import get_logger

        get_logger(__name__).warning(
            "Heterodyne stratification memory estimate is unsafe: peak %.1f MB "
            "exceeds the safe fraction of available RAM (n_points=%d). "
            "Proceeding (non-fatal).",
            float(mem_estimate.get("peak_memory_mb", 0.0)),
            int(phi_idx_filtered.shape[0]),
        )

    _hlog.log_stratified_complete(ssr, _reduced_chi2)

    info = {
        # Effective outcome (Fix 3): reflects the accepted layer when one replaced
        # popt, else the baseline adapter fit.
        "success": _eff_success,
        # SciPy termination reason (status->reason string from build_result_from_nlsq),
        # or the layer kind when a layer was accepted. Lets the result builder report
        # ``max_iter`` (graded on chi^2) instead of a blanket ``failed``/``poor`` when
        # the solver merely exhausted ``max_nfev``.
        "convergence_reason": _eff_reason,
        "cost": 0.5 * ssr,
        "nit": _eff_nit,
        "wall_time": _eff_wall,
        "n_data_points": _n_obs,  # the reduced-chi2 dof count in the result builder
        "n_data_rows": int(meta["n_data_points"]),  # masked rows included
        "n_held_scaling": _n_held_dof,  # held scaling slots are not parameters in the DOF
        "held_scaling_slots": ~vec_free[:n_scaling],  # their uncertainty is exactly 0
        "sigma2_noise": float(_sigma2_noise),
        "stratification_memory": mem_estimate,
    }
    # Thread the anti-degeneracy block into info so build_hybrid_streaming_result
    # surfaces the activation markers + (when present) ``controller_diagnostics``
    # in the public nlsq_diagnostics block, reaching parity with laminar's
    # stratified-LS path (strategies/stratified_ls.py line ~862).
    #
    # ``hierarchical_active`` / ``regularization_active`` are read by the result
    # builder via ``ad_block.get(..., False)`` — they are HONEST per the executed
    # branch: ``False`` on the default (flag-off) single-solve path, and ``True``
    # only when the gated ``execute_layers`` L2/L3 candidate was accepted by the
    # keep-better guard above. ``execute_layers_status`` is surfaced only when
    # the flag is on (so the flag-off result surface stays byte-identical);
    # ``covariance_is_placeholder`` marks an all-NaN covariance (host-jacfwd
    # recompute skipped or failed) so it is never mistaken for a real estimate.
    # (shear_weighting is L5-gated
    # off for two_component and set to the heterodyne sentinel inside the builder.)
    _ad_block: dict[str, Any] = {
        "hierarchical_active": hierarchical_active,
        "regularization_active": regularization_active,
        "per_angle_mode": mode,
    }
    if mode == "constant" and frozen is not None:
        # Thread the frozen per-angle quantile scaling through so
        # heterodyne_views.reconstruct_per_angle_scaling(mode="constant") can
        # read it from this path's nlsq_diagnostics, matching
        # heterodyne_constant_mode.py's key names.
        _row = slice(None) if _slot_to_row is None else _slot_to_row
        _ad_block["contrast_per_angle_fixed"] = np.asarray(frozen[0])[_row]
        _ad_block["offset_per_angle_fixed"] = np.asarray(frozen[1])[_row]
    if execute_layers_on:
        _ad_block["execute_layers"] = True
        _ad_block["execute_layers_status"] = execute_layers_status
        if _layer_outcome is not None:
            # Surface the accepted-layer provenance so production triage sees what
            # actually produced popt (Fix 3).
            _ad_block["execute_layers_kind"] = _layer_outcome["kind"]
            _ad_block["execute_layers_n_outer"] = int(_layer_outcome["n_outer"])
            _ad_block["execute_layers_converged"] = bool(_layer_outcome["success"])
    # Best-effort: controller diagnostics only when the controller was built.
    if _cov_placeholder:
        _ad_block["covariance_is_placeholder"] = True
        # Also at info top level: the builder's uncertainty guard and the
        # heterodyne_hybrid_streaming.py contract both read it from there.
        info["covariance_is_placeholder"] = True
    if ad_controller is not None:
        _ad_block["controller_diagnostics"] = ad_controller.get_diagnostics()
    info["anti_degeneracy"] = _ad_block
    return build_hybrid_streaming_result(
        model=model,
        popt=popt,
        pcov=pcov,
        info=info,
        # Duplicate angles share one scaling slot / one chi2 entry (slots are in
        # sorted-unique order), so label the slots, not the raw rows.
        phi_angles=(
            np.unique(phi) if len(np.unique(phi)) != len(np.asarray(phi)) else np.asarray(phi)
        ),
        per_angle_mode=mode,
        scaling_source="stratified_ls",
        chi2_per_angle=chi2_per_angle,
        stratification_diagnostics=strat_diag,
        parameter_names=joint_param_names,
    )
