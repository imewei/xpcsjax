.. _heterodyne_anti_degeneracy:

Heterodyne Anti-Degeneracy System (4 layers)
=============================================

Heterodyne uses a 4-layer anti-degeneracy defense, mirroring homodyne's
system minus L5 (shear-sensitivity weighting).

Per-Angle Modes
---------------

xpcsjax heterodyne supports the same three ``per_angle_mode`` values as
homodyne (``constant`` / ``averaged`` / ``individual``, resolved from the
``auto`` default; see
https://homodyne.readthedocs.io/en/latest/theory/anti_degeneracy.html
for full theory):

================ ============================== ===========================
Mode             Optimizer params (K=2, n_phi)  Notes
================ ============================== ===========================
``constant``     ``n_physics``                  beta, offset pre-estimated
                                                from quantile and frozen
``auto``         depends on n_phi:              recommended default
                 n_phi < 3 -> individual
                 n_phi >= 3 -> averaged
``individual``   ``n_physics + 2*n_phi``        free per-angle scaling
================ ============================== ===========================

Joint global escapes
--------------------

Beyond the per-angle defense layers, heterodyne provides two **joint-fit
global escapes** that search the full ``[physics | scaling]`` vector. Both are
**real global escapes** (no longer the Phase-6 minimal stubs):

``_fit_joint_cmaes_multi_phi`` (``enable_cmaes=True``)
  A **seed-pinned** CMA-ES global search over the joint vector, reusing the
  shared :func:`xpcsjax.optimization.nlsq.cmaes_wrapper.fit_with_cmaes`.

``_fit_joint_multistart`` (``multistart=True``)
  A **seed-pinned** Latin-Hypercube multistart sweep over the joint vector,
  reusing the shared ``run_multistart_nlsq`` (each start re-runs the plain
  joint fit seeded at ``x_start``).

These two functions serve ``individual`` mode. ``averaged`` and ``constant`` run
the same escapes through the ``global_escape_kind`` argument of their own
solvers (``constant`` searches physics only).

Both escapes are **keep-better** — they are accepted only if their data-only
cost under the configured ``loss`` (the SSR for ``linear``) is no worse than the
plain NLSQ joint fit — and **best-effort fall back** to the plain
joint fit on failure. This is the joint-fit global escape; the per-angle
escapes were already real. Together these closed the joint-escape parity gap
with ``laminar_flow``. The escapes are strategy-level and do **not** touch the
anti-degeneracy controller.

An escape result is tagged ``nlsq_diagnostics["global_escape"]`` (``"cmaes"`` or
``"multistart"``; the key is absent on a plain joint fit) and, **by
construction**, carries NaN ``covariance`` / ``uncertainties`` and
``n_iterations=0`` — the escape returns a pre-accepted (compared-and-kept)
vector with no covariance solve, so consumers needing uncertainties should
detect an escape result via the ``global_escape`` tag. When the search does not
win, the tag is ``"cmaes_warmstart_kept"``, ``"multistart_warmstart_kept"`` or
``"multistart_default_kept"``. ``"cmaes_warmstart_auto_skip"`` means the search was
skipped; it keeps the plain fit's covariance, and the other tags have none.

Defense Layers
--------------

The table below summarises which layers are active on each heterodyne solve
path.  "Gated" means the layer runs only for the listed
``per_angle_mode`` values.

A ``two_component`` fit below 1M points normally runs on the shared engine route
(``fit_two_component_via_engine``), which applies L1 only. The direct joint
solve (``fit_nlsq_multi_phi``, called the standard path below) runs when CMA-ES
or flat ``multistart`` is on, or when the engine route declines or fails
(duplicate phi, masking or non-uniform weights, non-unit weights under a robust
loss, fixed or tied physics). A single-angle fit runs both and keeps the one
with the lower cost under the configured loss (chi-squared for ``linear``).

.. list-table:: Layer activation by path
   :header-rows: 1
   :widths: 10 30 20 40

   * - Layer
     - Direct joint solve (standard path)
     - STREAMING path
     - Notes
   * - L1
     - all modes
     - all modes
     - averaged/individual/constant reparameterization of the scaling tail
   * - L2
     - ``averaged``/``individual`` (inline two-stage); no-op for
       ``constant``
     - ``individual`` only
     - Standard and STREAMING paths gate L2 differently for ``averaged``
       -- see the L2 prose below
   * - L3
     - ``individual``; zero penalty in ``averaged``; off in ``constant``
     - whenever there is a scaling tail (group-variance config on plain
       branch; ``compute_regularization_jax`` in hier. loss), unless
       ``anti_degeneracy.enable`` or ``regularization.enable`` is false or
       ``mode`` is ``"none"``
     - Mode-aware group indices
   * - L4
     - ``averaged``/``individual``
     - constructed whenever there is a scaling tail, unless
       ``anti_degeneracy.enable`` or ``gradient_monitoring.enable`` is false;
       the plain branch passes it as ``callback=`` and the L2 branch checks it
       from its ``grad_fn``
     - Strictly observational where it runs; monitor-on == monitor-off
       objective
   * - L5
     - not applicable
     - not applicable
     - ``laminar_flow``-only; ``result.nlsq_diagnostics`` reports
       ``'not_applicable_heterodyne'``

L1: Mode-level reparameterization
  Selected by ``per_angle_mode``. Removes the flat optimization direction
  algebraically.  Active on both the standard joint-fit path and the
  STREAMING path for all modes except ``constant`` (which freezes
  the scaling tail entirely inside the JIT closure).

L2: Hierarchical optimization
  **The standard path and the STREAMING path gate L2 on different
  per-angle modes** -- this is a real asymmetry, not a typo.

  **Standard path:** activated by ``config.enable_hierarchical`` for the
  ``averaged`` and ``individual`` **joint** solves
  (``_fit_joint_averaged_multi_phi`` / ``_fit_joint_multi_phi``), for any
  number of angles including one. Runs as a two-stage solve: stage 1 fits
  the physics-only parameters with quantile-frozen scaling (the same path
  the standalone ``constant`` mode uses); stage 2 warm-starts the joint
  solve, scaling included, from the stage-1 estimate.
  ``result.nlsq_diagnostics`` records
  ``hierarchical_scope='full_two_stage'``, ``hierarchical_stage1_chi2``
  and ``hierarchical_stage2_chi2``. This is an inline two-stage
  implementation, not a delegation to the shared
  :class:`~xpcsjax.optimization.nlsq.hierarchical.HierarchicalOptimizer`
  (used by the STREAMING path below) — see the follow-up tracking item for
  unifying with homodyne's helper.

  **Stratified least-squares path (1M points and up):** runs only with
  ``execute_layers: true`` and ``individual`` scaling, starting from the
  baseline solve, and is kept only if it is no worse. ``max_outer_iterations``,
  ``physical_max_iterations`` and ``per_angle_max_iterations`` come from the
  ``hierarchical`` block. An absent or ``null`` stage limit means unlimited: the
  stage stops on its tolerance, or when the loss falls by less than 1e-9
  (relative) over 20 iterations.

  ``constant`` mode is the stage-1 solve itself, so it has no stage 2 and
  reports ``hierarchical_scope='constant_mode_no_stage2'`` when
  ``enable_hierarchical`` was requested anyway.

  **STREAMING path:** wired via
  :class:`~xpcsjax.optimization.nlsq.hierarchical.HierarchicalOptimizer`
  and gated to ``individual`` mode (i.e. ``not use_constant``
  — exactly mirroring laminar_flow's streaming gate). ``averaged`` and
  ``constant`` modes skip L2 because they have at most 2 per-angle DoF, so
  the per-angle scaling cannot absorb angle-dependent physics.

  The STREAMING path builds its parameter vector directly as
  ``[contrast, offset, physics]`` (per-angle-scaling-first) -- this is
  already the ``[per_angle_params, physical_params]`` layout that
  :class:`~xpcsjax.optimization.nlsq.hierarchical.HierarchicalOptimizer`
  expects, so **no permutation is needed**; the vector is passed straight
  through as ``p0``. The loss, gradient and Hessian are computed in chunks of
  ``chunk_size`` rows. Under ``loss: linear`` the covariance on this path is
  computed from the Hessian of the loss function (``2 s^2 (H^{-1})``, with no
  pseudo-inverse); under any other loss it is the reweighted Gauss-Newton
  covariance. The Hessian form becomes an
  all-NaN placeholder (``info["covariance_is_placeholder"] = True``) when the
  Hessian computation raises or the Hessian is non-finite, not positive-definite
  or numerically rank-deficient. When the L4 monitor runs its post-solve
  fallback after such a placeholder, the condition number it reports is ``NaN``.
  The L4 monitor is applied inside the L2 branch's own
  ``grad_fn`` closure,
  which calls ``gradient_monitor.check(...)`` on every hierarchical-solver
  gradient evaluation.

L3: Adaptive CV regularization
  Activated by ``config.regularization_mode != 'none'``. On the standard
  (joint-fit) path it appends one JAX-traceable penalty row per scaling group
  (contrast, offset) to the residual. The mode sets what the rows add to the
  loss, with ``lambda`` used as configured (no auto-tuning, and no factor for
  the MSE or the number of points):

  * ``relative`` (flat name ``adaptive``): ``lambda * CV^2``;
  * ``absolute`` (flat name ``tikhonov``): ``lambda * Var``;
  * ``auto``: ``relative`` above 5 angles, else ``absolute``.

  In ``averaged`` mode both groups hold one value, so every mode adds zero.
  The stratified least-squares path (``execute_layers``) applies the CV penalty
  whatever the mode.
  Active group indices and penalty weights are recorded in
  ``result.nlsq_diagnostics['regularization']``.

L4: Gradient collapse monitor
  Activated by ``config.enable_gradient_monitoring``. Implemented as a
  **per-iteration** gradient-collapse monitor **shared with homodyne**:
  ``build_gradient_collapse_callback`` builds an NLSQ ``curve_fit``
  callback that, each iteration, feeds the physical/per-angle gradient
  ratio to a :class:`GradientCollapseMonitor`. The monitor is **strictly
  diagnostic** — it observes the solve and never mutates it, so a fit with
  monitoring enabled is **bit-identical** to one with it disabled
  (including the homodyne ``rtol=1e-10`` characterization baselines).

  When the solver callback never fires (e.g. a solve path that does not
  forward per-iteration callbacks), L4 falls back to a **post-solve
  covariance-condition** check: the joint solver's covariance matrix is
  decomposed via SVD and the condition number ``σ_max / σ_min`` is used as
  a proxy for gradient collapse. The two paths are distinguished by the
  ``mechanism`` field of the diagnostics block (see below).

  ``config.gradient_consecutive_triggers`` is now **effective**: it sets
  the number of consecutive low-ratio iterations required before
  ``collapse_detected`` is raised.

  The L4 block lives at ``result.nlsq_diagnostics['gradient_monitor']``
  and carries these keys:

  ``collapse_detected`` : bool
    Whether gradient collapse was confirmed.
  ``trigger_count`` : int
    Number of recorded collapse events.
  ``min_gradient_ratio`` / ``max_gradient_ratio`` : float
    Extremes of the observed physical/per-angle gradient ratio
    (``nan`` when no observations were recorded).
  ``n_observations`` : int
    Number of per-iteration observations the callback recorded.
  ``ratio_threshold`` : float
    The configured collapse ratio threshold.
  ``consecutive_triggers`` : int
    The configured consecutive-trigger count
    (``config.gradient_consecutive_triggers``).
  ``mechanism`` : str
    Which path produced the block — ``'per_iteration_gradient_ratio'``
    when the callback recorded ≥ 1 observation, or
    ``'post_solve_fallback'`` when it recorded none and the post-solve
    covariance-condition check ran instead.

L5: Shear-sensitivity weighting (laminar_flow ONLY)
  L5 up-weights data near the flow direction phi0 to exploit *laminar_flow's*
  shear-sensitivity peak (``d g1_shear / d gamma_dot`` is zero at
  ``cos(phi0 - phi) = 0`` and, for small shear, grows with
  ``|cos(phi0 - phi)|``). It is
  tied to laminar_flow's shear-rate (``gamma_dot``) kernel and is active for
  ``laminar_flow`` only — the static modes have no flow term, so L5 is gated
  off for them too (see ``_LAYER_GATES`` in ``anti_degeneracy_controller.py``).

  The heterodyne two-component model has its OWN velocity/flow term
  (``v0``, ``v_offset``, ``phi0_het``), but it is **structurally different** from
  laminar_flow's shear rate, so laminar_flow's shear-sensitivity weighting does
  not transfer. The component fractions do not depend on phi; the velocity
  enters only through the cross-term phase ``q cos(phi + phi0_het) * integral(v)``,
  which already varies with phi. An additional ``cos(phi0 - phi)`` weight
  therefore has no physics motivation. xpcsjax heterodyne therefore omits L5; see
  ``result.nlsq_diagnostics['shear_weighting'] == 'not_applicable_heterodyne'``
  for the explicit marker.

  This is a structural decision, not a TODO.

Symmetric diagnostics contract
------------------------------

Both ``laminar_flow`` and ``two_component`` emit the same top-level
``nlsq_diagnostics`` activation keys —
``{hierarchical_active, regularization_active, shear_weighting}``, plus
``gradient_monitor`` when L4 ran, plus ``per_angle_mode`` on paths that
expose it — via the shared assembler
``xpcsjax.optimization.nlsq.anti_degeneracy_diagnostics.assemble_anti_degeneracy_diagnostics``.
The ``*_active`` flags are **always present**, taking the value ``False`` when
the corresponding layer did not run, so a caller can read the same key set
regardless of mode. ``two_component`` results report
``shear_weighting='not_applicable_heterodyne'``; ``'laminar_flow_inactive'``
appears only in the streaming path's internal ``info["anti_degeneracy"]``
block.

These flat top-level activation keys are emitted on **every** laminar path —
in-memory, HYBRID_STREAMING, stratified-LS (≥1 M points), sequential, and
out-of-core — as well as on all heterodyne paths, including the STREAMING path.
The values are honest per path: HYBRID_STREAMING (both homodyne and heterodyne)
reports the real active L2/L3 it ran, while sequential and out-of-core report
inactive markers (``hierarchical_active=False``,
``regularization_active=False``) because those layers do not run there.
Stratified-LS reports the same unless ``execute_layers`` is on. Then the markers
report what that step recorded; on ``laminar_flow``, when no L2 solve applies,
L3 is marked active without a second solve.

Parity contract: mechanism + objective, not rtol=1e-10
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The parity contract for heterodyne streaming anti-degeneracy is **mechanism +
objective parity** with ``laminar_flow`` streaming — not the ``rtol=1e-10``
bit-identical gate used by the homodyne characterization baselines. The
rtol=1e-10 gate is homodyne-specific: it tests that the homodyne engine still
matches its committed golden snapshots. Heterodyne fits a structurally different model, so the
equivalent contract is:

1. **Mechanism parity** — the same defense layers (L1–L4) are wired on the
   streaming path, with the same gating rules (L2 only for
   ``individual``; L5 omitted).
2. **Objective parity** — optimized-scaling SSR ≤ frozen-scaling baseline
   (``info["ssr"] <= info["ssr_frozen_baseline"]``), verified in
   ``tests/optimization/test_heterodyne_hybrid_streaming.py``.
