.. _heterodyne_memory_strategy:

Heterodyne Memory Strategy and Angle Stratification
=====================================================

Starting with the Task-14 branch, the heterodyne (``two_component``) NLSQ
path mirrors homodyne's memory-aware angle-stratification mechanism.  This
page documents the decision flow, the activation thresholds, the intentional
deviation from homodyne's 100k–1 M regime, the default-on shuffle, and the
configuration knobs.

Overview
--------

When ``hybrid_streaming.enable`` is set,
``heterodyne_memory.select_nlsq_strategy`` classifies the dataset into one of
three memory tiers (``STANDARD``, ``LARGE``, ``STREAMING``).  The dispatch in
``_fit_nlsq_heterodyne`` (``xpcsjax/optimization/nlsq/__init__.py``) is:

1. **CMA-ES escape** — highest precedence; config-gated on the flat
   ``enable_cmaes`` boolean alone (no scale-ratio or other runtime check —
   unlike homodyne's ``cmaes.enable``, which additionally requires the
   parameter bounds' scale ratio to exceed a static threshold). Decided
   before dispatch, not raised by the anti-degeneracy controller.
2. **Multi-start** — LHS multistart when ``optimization.nlsq.multi_start.enable``.
3. **Hybrid streaming** — when ``tier ∈ {LARGE, STREAMING}`` and
   ``optimization.nlsq.hybrid_streaming.enable = true``; this path is inherently
   stratified by angle chunk.  The streaming path **optimizes** the per-angle
   scaling tail (contrast + offset) via the ``per_angle_mode`` dispatch
   (``anti_degeneracy_config.per_angle_mode``) and runs L1–L4 anti-degeneracy
   layers.  See :ref:`Streaming anti-degeneracy <streaming_antidegeneracy>`
   below.
4. **Stratified least-squares** — when hybrid streaming did not take the fit,
   CMA-ES and multistart are off,
   ``should_use_stratification(n_points, n_phi, per_angle_scaling=True,
   imbalance_ratio=0.0)`` returns ``True``, the angle imbalance is within the
   configured ``max_imbalance_ratio`` **and** ``n_points ≥ 1 000 000``; uses
   ``fit_heterodyne_stratified_least_squares``
   (``xpcsjax/optimization/nlsq/heterodyne_stratified_ls.py``).
5. **Engine route** — all remaining cases (``fit_two_component_via_engine``),
   falling back to ``fit_nlsq_multi_phi``, which also serves CMA-ES and flat
   ``multistart`` fits.

Stratified least-squares module
--------------------------------

``fit_heterodyne_stratified_least_squares`` implements angle stratification
for the heterodyne model via three building blocks:

* ``make_scaling_expander`` — constructs the per-angle scaling expansion for
  the active ``per_angle_mode`` (``constant``, ``averaged``, or
  ``individual``).
* ``build_joint_pointwise_residual`` — assembles the full residual vector
  as a flat concatenation of per-angle residuals.
* ``strategies/chunking.py`` — model-agnostic data-layout helper shared with
  homodyne; handles the angle-stratified chunking of the ``(n_phi, N, N)``
  data arrays.

Activation gate: ≥ 1 M points
------------------------------

Heterodyne stratification engages **only when** ``n_points ≥ 1 000 000``.

This differs from homodyne, which has an additional 100k–1 M "shuffle-only"
regime where it reorders + shuffles data while still using the standard solver.
That shuffle-only regime does not exist for heterodyne.  Below 1 M points
heterodyne uses the engine route.

.. list-table:: Stratification activation by point count
   :header-rows: 1
   :widths: 25 35 40

   * - Point count
     - Homodyne behaviour
     - Heterodyne behaviour
   * - < 100 000
     - Standard solver
     - Engine route
   * - 100 000 – 1 000 000
     - Shuffle-only (reorder, standard solver)
     - Engine route
   * - ≥ 1 000 000
     - Stratified LS
     - Stratified LS (this feature)

Default-on seed-42 pre-shuffle
-------------------------------

When stratified-LS activates, a seed-42 pre-shuffle of the flattened point
list is applied before chunk assignment.  This is **default-on** and mirrors
homodyne's local-minimum-avoidance practice.  The shuffle is
**objective-invariant**: reordering residual elements does not change the sum
of squared residuals, so the SSR reported by the stratified path equals the
SSR that the in-memory joint fit would report for the same converged
parameters.  The equivalence test
(``tests/optimization/test_heterodyne_stratified_ls.py``) verifies the
cross-path SSR at rtol 1e-9, with the shuffle off.

.. note::
   Set ``optimization.stratification.enabled: false`` to disable the shuffle
   and stratified-LS entirely; fits at all point counts then take the engine
   route.

Configuration
-------------

All stratification knobs live under ``optimization.stratification`` in the
mode YAML (e.g. ``xpcsjax_two_component.yaml``):

.. code-block:: yaml

   optimization:
     stratification:
       enabled: auto           # "auto" (default-on) | true | false
       target_chunk_size: 100000
       max_imbalance_ratio: 5.0
       force_sequential_fallback: false
       check_memory_safety: true
       use_index_based: false

``enabled: false`` disables stratified least-squares; ``true`` and ``"auto"``
(default) are equivalent for heterodyne, and the 1 M-point gate still applies.
The remaining keys match homodyne's stratification config and control how angle
chunks are balanced and whether memory-safety checks are enforced before chunk
assembly.  ``force_sequential_fallback`` is parsed but has no effect on the
heterodyne path.

.. _streaming_antidegeneracy:

Streaming anti-degeneracy (Gap D closed)
-----------------------------------------

The STREAMING tier previously froze the quantile-estimated per-angle scaling
inside the JIT closure and ran no anti-degeneracy layers.  This has been
closed: heterodyne streaming now **optimizes** the scaling tail and runs
**L1–L4**, reaching mechanism parity with ``laminar_flow`` streaming.

Per-angle mode dispatch
~~~~~~~~~~~~~~~~~~~~~~~

The scaling treatment is selected by ``anti_degeneracy_config.per_angle_mode``:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - ``per_angle_mode`` value
     - Optimized params
     - Notes
   * - ``"constant"``
     - none (scaling frozen)
     - Explicit opt-out; freezes scaling (no L1/L2/L3). The resolved-mode
       token actually produced by ``_resolve_streaming_per_angle_mode`` is
       the canonical ``"constant"`` -- not a separate
       ``"fixed_constant"`` value.
   * - ``"auto"`` → ``"averaged"`` / ``"individual"``
     - 2 (mean) at ``n_phi ≥ threshold``; else 2·n_phi
     - **THE DEFAULT**, including when ``anti_degeneracy_config`` is absent or ``None`` (mirrors laminar — no "freeze when unconfigured" special case). Resolves to ``"averaged"`` at ``n_phi ≥ constant_scaling_threshold`` (default 3), else ``"individual"``.
   * - ``"individual"``
     - 2 × n_phi
     - Per-angle contrast + offset optimized jointly.

Layer activation on the STREAMING path
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **L1** — active for all optimized modes (``averaged``, ``individual``);
  skipped for ``constant`` (no tail to reparameterize).
- **L2** — active for ``individual`` only, gated identically to
  ``laminar_flow`` streaming (``not use_constant``).  ``averaged`` and
  ``constant`` have ≤ 2 per-angle DoF so hierarchical alternation is not
  needed.  The streaming path builds its parameter vector directly as
  ``[contrast, offset, physics]``, which is already the
  ``[per_angle_params, physical_params]`` layout
  :class:`~xpcsjax.optimization.nlsq.hierarchical.HierarchicalOptimizer`
  expects (see its own docstring) -- it is passed straight through with no
  permutation step. The loss, gradient and Hessian are computed in chunks of
  ``chunk_size`` rows (see below). Under ``loss: linear`` the covariance is
  ``2 s^2 (H^{-1})`` from the Hessian of the loss; under any other loss it is the
  reweighted Gauss-Newton covariance. A Hessian that is non-finite, not positive-definite,
  nearly singular or whose computation raises gives an all-NaN covariance with
  ``covariance_is_placeholder`` (no pseudo-inverse), logged as an error since the
  reported uncertainties are then not meaningful.
- **L3** — active whenever there is a scaling tail (``per_angle_scaling``
  is true), and skipped when ``regularization.enable`` is false or
  ``regularization.mode`` is ``"none"``. Uses group-variance config on the
  plain branch and ``compute_regularization_jax`` inside the hierarchical
  loss.
- **L4** — the monitor is constructed whenever
  ``gradient_monitoring.enable`` (default ``True``) and there is a scaling
  tail. The plain (non-hierarchical) branch passes it to ``optimizer.fit(...)``
  as ``callback=``; the L2 branch checks it from its ``grad_fn`` closure.
  Strictly observational: monitor-on == monitor-off objective.
- **L5** — omitted by design (``laminar_flow``-only); the diagnostics block
  reports the ``'laminar_flow_inactive'`` sentinel.

If any scaling slot is held (equal bounds), or ``anti_degeneracy.enable`` is
false, L2--L4 are skipped on this path.

Uncertainties (``sigma``) on the streaming path
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

NLSQ's streaming optimizer takes no ``sigma``. The plain (non-hierarchical)
``two_component`` branch handles it as follows.

- Masked pixels (zero weights) are left out of the data given to the
  optimizer.
- If every remaining ``sigma`` is exactly equal, plain least squares over
  those pixels is the weighted fit, and no ``sigma`` is passed.
- Otherwise the solve is declined with ``NotImplementedError``. This path has
  no fallback, so the error reaches the caller. The exception is a fit with a
  held scaling slot: data and model are then divided by ``sigma``.
- Under ``loss: linear``, a fit that carries ``sigma`` reports NaN uncertainties with
  ``covariance_is_placeholder``: the streaming covariance has no rank check
  yet. Weights that are all one count as no ``sigma``.

The hierarchical (L2) branch weights its own loss and accepts uneven
``sigma``. On both branches the quantile scaling estimate skips masked pixels,
and on the plain branch the gradient monitor does too.

``laminar_flow`` always carries ``sigma`` (0.01 is filled in when the data has
none). Its plain branch streams a fit when per-angle scaling is on in
``averaged`` or ``constant`` mode, no custom ``group_variance_indices`` is set
while layer 3 is on, and no two times lie within 1e-15 of each other. Data and
model are then divided by ``sigma``, and NLSQ is given none. Diagonal rows and rows with ``sigma`` at or
below 1e-10, or not finite, are left out; a warning and
``n_rows_dropped_sigma`` in the streaming diagnostics count the off-diagonal rows
dropped for ``sigma``. If no row remains, the fit raises an error.

On every streaming branch, ``t1`` and ``t2`` columns that hold different times
raise ``NLSQTimeAxisError``, with no fallback.

An eligible fit falls back to stratified least-squares if a solver phase fails,
if its result is rejected (a non-finite parameter or cost, or a weighted cost
above the starting cost by more than a relative 1e-9) or if the solve raises
``ValueError``, ``RuntimeError``, ``MemoryError`` or ``OSError``.

Under ``loss: linear``, other plain-branch solves with ``sigma`` are still refused
and fall back, as before: ``individual`` mode and the static modes (when layer 2 is off),
per-angle scaling switched off, custom ``group_variance_indices`` under layer 3,
and two times within 1e-15 of each other. Under a non-linear loss they are divided by
``sigma`` and streamed. The layer 2 (hierarchical) branch weights its own loss.
``device_info`` records ``fallback_occurred`` and ``fallback_reason``.

The layer 2 branch of both ``laminar_flow`` and ``two_component`` computes its
loss, gradient and Hessian in chunks of ``chunk_size`` rows and adds them up
(``two_component``: the ``chunk_size`` of the hybrid streaming configuration). The
input data and the final residual vector stay in memory, and the result is still built
by evaluating the model on all rows at once. Under ``loss: linear``, a Hessian that is non-finite, not positive-definite or
numerically rank-deficient gives NaN uncertainties with
``covariance_is_placeholder``.

Some weak-shear ``averaged`` fits end at the iteration limit and report
``max_iter``.

Diagnostics
~~~~~~~~~~~

The streaming path emits the symmetric ``info["anti_degeneracy"]`` block via
the shared
:func:`~xpcsjax.optimization.nlsq.anti_degeneracy_diagnostics.assemble_anti_degeneracy_diagnostics`
assembler.  Keys: ``hierarchical_active``, ``regularization_active``,
``shear_weighting`` (always ``'laminar_flow_inactive'``), ``gradient_monitor``
(when L4 ran), and ``per_angle_mode``.  The SSR of the optimized solution is
available at ``info["ssr"]``; the frozen-scaling baseline SSR at
``info["ssr_frozen_baseline"]`` (``ssr <= ssr_frozen_baseline`` is the
objective-parity invariant).

Parity notes
------------

* **Mechanism parity, not numerical parity.** The stratified-LS path fits the
  same heterodyne model as the in-memory joint fit; results may differ
  slightly due to landing in different local minima (the ~0.17 % χ² spread
  documented for the C044 ``two_component`` degeneracy case is normal).  The
  objective is conserved: ``sum(chi2_per_angle) == chi_squared`` holds exactly.
* **SSR conservation.** The cross-evaluation invariant is verified in the
  equivalence test: evaluating either path's parameters through the other
  path's residual function gives the same SSR at rtol 1e-9.
* **Streaming parity contract.** The STREAMING anti-degeneracy contract is
  mechanism + objective parity with ``laminar_flow`` streaming (not
  ``rtol=1e-10`` — that gate is homodyne-specific).  See
  :ref:`heterodyne_anti_degeneracy` for details.
* **L5 not applicable.** As described in :ref:`heterodyne_anti_degeneracy`,
  L5 shear-sensitivity weighting is ``laminar_flow``-only and does not apply
  to the heterodyne two-component model; this remains true on all heterodyne
  paths including stratified-LS and streaming.

Memory profile and known limitations
-------------------------------------

The ≥1M stratified-LS path solves **all** real data points (no subsampling —
silent downsampling is prohibited).  At the C044 scale (23 angles × 1001 × 1001
≈ 23M points, 16 joint parameters) the dominant resident cost during the solve
is the **dense Jacobian** that ``trf`` forms each iteration: ``N × n_params``
float64 (≈ 2.9 GB at 23M × 16) plus the forward-mode AD tangents threaded
through the pointwise kernel.  On a memory-tight host this transient drives the
``AdvancedMemoryManager`` pressure monitor across its 75 % / 90 % thresholds; the
pressure is **live working-set arrays, not a leak**, and recovers between
iterations.

What the package does about it:

* **The per-iteration Jacobian is owned by the external ``nlsq`` library**
  (``CurveFit`` with ``x_scale="jac"``); the adapter passes no analytic
  Jacobian.  It is **not** reducible from xpcsjax without changing ``x_scale`` /
  ``method`` or modifying ``nlsq`` — either of which would perturb the
  non-convex ``trf`` + ``soft_l1`` solve and risk a different (worse) local
  basin, with no ``rtol`` gate to catch the regression.  It is therefore left
  unchanged by design.
* **The post-solve covariance Jacobian *is* owned by xpcsjax** and is computed
  with a column-blocked forward-mode JVP (``_chunked_jacfwd_dense`` in
  ``covariance.py``) that is byte-identical to ``jax.jacfwd``
  (verified at ``rtol ≤ 1e-12``) but caps the AD-tangent width, cutting the one
  xpcsjax-controlled multi-GB spike.  This affects covariance only, never the
  fit trajectory.
* **That covariance is rank-checked** the same way as on the other paths.  A
  rank-deficient Jacobian gives a pseudo-inverse only when the ``f0``/``f2``
  pair is its one dependency (the pair is then listed in
  ``covariance_unidentified_parameters``); otherwise the uncertainties are
  ``NaN`` and ``covariance_is_placeholder`` is set.  The check builds its R
  factor in row blocks, so it adds no second copy of the Jacobian.
* **Pressure logging is regime-aware.** When GC repeatedly frees nothing — the
  signal that pressure is live JAX/NumPy arrays — the monitor demotes the
  warning to DEBUG and the critical event to a reframed WARNING ("live arrays,
  best-effort cleanup only; not a leak"), and gates ``jax.clear_caches()``
  (which would otherwise force XLA recompiles mid-solve) behind that same
  signal plus a cooldown.  The 90 %+ state stays *visible* in case of a genuine
  OOM climb, but stops reading as an actionable defect during a normal hot
  solve.

Future work (not implemented — each alters results and needs parity verification):

* **Workload-level reduction of the dense-Jacobian peak.** The only way to cut
  the ≈ 2.9 GB / iteration peak without basin risk is to feed fewer points to
  the dense solve — e.g. an out-of-core tier below the in-memory stratified-LS
  path, or a coarser ``stratification.target_chunk_size``.  Both change the
  numerics and must be validated against the objective (optimized SSR ≤ frozen
  baseline) before adoption.  Subsampling the data is **not** an option (no
  silent downsampling).
* **Upstream chunked/blockwise Jacobian.** A memory-bounded Jacobian that
  accumulates ``JᵀJ`` blockwise belongs in ``nlsq`` itself (or in a future
  solver robust to the pointwise evaluator).  Tracked alongside the
  pointwise-evaluator basin-fragility note in the heterodyne engine-route
  documentation.
