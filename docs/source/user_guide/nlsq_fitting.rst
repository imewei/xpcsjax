NLSQ fitting
============

.. currentmodule:: xpcsjax


This page covers what happens inside :func:`xpcsjax.optimization.nlsq.fit_nlsq` between
the moment you pass it a data dictionary and the moment it returns an
:class:`xpcsjax.optimization.nlsq.results.OptimizationResult`. The mechanics matter because, in
practice, "the fit didn't converge" is the most common operational
issue with XPCS data, and the path to fixing it goes through the
strategy router, the bounds layer, and (if necessary) the
anti-degeneracy controller.

Division of labour with the upstream NLSQ library
-------------------------------------------------

xpcsjax depends on the upstream ``nlsq>=0.8.2`` package. The split of
responsibilities is non-negotiable:

NLSQ owns
~~~~~~~~~

* The ``CurveFit`` JIT cache.
* The ``curve_fit`` entry point and its trust-region (Levenberg–
  Marquardt) inner solver.
* All low-level Jacobian and Gauss–Newton step machinery.

xpcsjax owns
~~~~~~~~~~~~

* Strategy selection (``select_nlsq_strategy``): in-memory vs
  out-of-core vs hybrid-streaming, plus the separate stratified-LS route
  (see `Strategy selection`_).
* The five-layer anti-degeneracy controller
  (:mod:`xpcsjax.optimization.nlsq.anti_degeneracy_controller`).
* CMA-ES escape, opt-in from the configuration
  (:mod:`xpcsjax.optimization.nlsq.cmaes_wrapper`).
* Latin Hypercube Sampling (LHS) multistart
  (:mod:`xpcsjax.optimization.nlsq.multistart`).
* Bounds plumbing and shear parameter transforms
  (:mod:`xpcsjax.optimization.nlsq.transforms`).
* Angle-stratified chunking for large datasets.
* Shear-weighting for laminar-flow analyses
  (:mod:`xpcsjax.optimization.nlsq.shear_weighting`).

.. warning::

   Do not call ``nlsq.fit()`` (NLSQ's higher-level unified entry point)
   from within xpcsjax. xpcsjax routes memory and strategy itself.
   xpcsjax calls NLSQ's solvers (``CurveFit``, ``LeastSquares``, the
   streaming and CMA-ES optimizers) directly.

   The previous-generation ``WorkflowSelector`` was removed in NLSQ
   v0.6.0; if you see code calling it anywhere in xpcsjax, that is a
   regression to be removed, not an extension point.

Strategy selection
------------------

``select_nlsq_strategy`` picks the memory tier from:

* The number of data points.
* The number of fitted parameters.
* The memory budget.

…and returns one of three strategy tags (the ``NLSQStrategy`` enum
``STANDARD`` / ``OUT_OF_CORE`` / ``HYBRID_STREAMING``):

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Strategy
     - When it is selected
   * - in-memory (``STANDARD``)
     - Estimated peak Jacobian memory fits the budget.
   * - out-of-core (``OUT_OF_CORE``)
     - Peak Jacobian memory exceeds the budget; :math:`J^\top J` is
       accumulated chunk by chunk.
   * - hybrid-streaming (``HYBRID_STREAMING``)
     - Even the int64 index array (8 bytes per point) exceeds the budget.

Angle-stratified least squares (a least-squares solve over angle-stratified
chunks, used with per-angle scaling in any per-angle mode) is a **separate**
dispatch path that engages at :math:`\geq 1\text{M}` correlation points; it is
not a value returned by :func:`~xpcsjax.optimization.nlsq.select_nlsq_strategy`.

``two_component`` has its own tiers: it uses hybrid streaming when
``hybrid_streaming.enable`` is true and the data exceed the memory budget
(CMA-ES and multistart take precedence).

No single result field records the path on every route; read the log.
``streaming_diagnostics`` and ``stratification_diagnostics`` can both be
``None``.

Bounds and parameter transforms
-------------------------------

Bounds are specified in YAML under ``parameter_space.bounds`` — a list of
``{name, min, max}`` entries, one per parameter, matching every shipped
template. They are pulled by
:meth:`xpcsjax.config.ConfigManager.get_parameter_bounds` and passed to the
optimiser.

The in-memory solves hand the bounds to NLSQ's bounded ``trf`` solver. No
bounded-to-unconstrained transform is applied
(:mod:`xpcsjax.optimization.nlsq.transforms` holds only the optional
``laminar_flow`` shear transforms).

Practical consequences:

* Bounds are always honoured. There is no path through the optimiser
  that violates them.
* Wide, physically-motivated bounds are preferable to tight ones.
* Parameters span many orders of magnitude, so ``JAX_ENABLE_X64=1`` is
  mandatory at the package level.

Each entry is merged into the parameter registry at load time. Naming a
parameter already in the registry overrides its bounds; naming an
unregistered parameter *without* both ``min`` and ``max`` raises
``ValueError`` immediately (rather than deferring to a confusing
``KeyError`` later); naming one *with* both is accepted as a new tracked
bound with no warning. (Heterodyne's alias-resolving
``ParameterSpace.from_config`` path is more lenient — see
:ref:`parameter_space_bounds` — but ``ConfigManager.get_parameter_bounds``
above goes through the shared ``ParameterManager``, which does not
warn-and-skip.)

.. code-block:: yaml

   parameter_space:
     bounds:
       - {name: D0,       min: 1.0e+1,  max: 1.0e+5}
       - {name: alpha,    min: -1.0,   max: 1.0}
       - {name: D_offset, min: -1.0e+3, max: 1.0e+3}

Loss function
-------------

``optimization.nlsq.loss`` (``linear``, ``soft_l1``, ``huber``, ``cauchy`` or
``arctan``; the templates ship ``soft_l1``) is minimized on every route: the
in-memory, stratified least-squares, sequential per-angle, hybrid-streaming,
out-of-core and CMA-ES routes, and the ``two_component`` fallback tiers. Routes
whose solver cannot take ``loss=`` from NLSQ minimize the equivalent
transformed residual instead. ``loss: linear`` is plain least squares.

* ``chi_squared`` and ``reduced_chi_squared`` are always the plain sum of
  squares of the raw residual, whatever the loss. The out-of-core route's
  ``info`` also carries ``cost`` and ``loss`` under a non-linear loss.
* Under a non-linear loss, candidates are ranked by the cost under the
  configured loss, not by ``chi_squared``: multistart starts, layer 2/3
  candidates, fallback tiers and CMA-ES keep-better comparisons. A kept
  candidate can therefore have a higher ``chi_squared`` than the one it beat. A
  candidate whose cost is not finite is never kept.
* An unknown loss name is rejected when the fit starts, before any solve.
* On ``two_component`` fits ``lm`` is changed to ``trf`` under a non-linear
  loss, because NLSQ's ``lm`` supports only ``linear``.
* ``cmaes.refinement_loss`` is unset by default, so the CMA-ES polish follows
  ``loss``. An explicit value applies to the polish only.

Convergence criteria
--------------------

Convergence is governed by:

* ``laminar_flow`` and static modes: ``optimization.nlsq.tolerance``
  (``ftol`` takes precedence on most routes; the sequential route reads only
  ``tolerance``) and the evaluation limit
  ``optimization.nlsq.max_iterations`` (out-of-core reads
  ``optimization.max_iterations``).
* ``two_component``: ``optimization.nlsq.ftol`` and the evaluation limit
  ``optimization.nlsq.max_nfev``.
* The internal trust-region step-size floor.

A run terminates with one of these statuses, recorded on the result
as :attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.convergence_status`:

``"converged"``
    Tolerance reached within the iteration budget. Most fits should
    land here.

``"max_iter"``
    Iteration cap hit without satisfying the tolerance. This is
    typically a sign that the initial point was very far from the
    solution, or that bounds are too tight, or that the model family
    is mis-specified.

``"failed"``
    The solver could not produce a valid step (numerical breakdown,
    NaN/Inf in the Jacobian, etc.). When this status appears, check
    the ``recovery_actions`` trail on the result; xpcsjax usually
    attempts at least one rescue before giving up.

``"partial"``
    The fit only partially converged — e.g. mixed per-angle success in a
    heterodyne joint fit, or a fallback/executor path that finished
    without a clean success flag. Typically pairs with a ``"marginal"``
    ``quality_flag``; inspect the per-angle diagnostics before reporting.
    A fit whose chunked solver dropped chunks is also ``"partial"`` (a single
    fit that is ``"failed"`` stays ``"failed"``), with ``quality_flag``
    ``"unknown"`` and ``NaN`` uncertainties; a fixed parameter still reports
    0.0 on a flagged single fit (see the ``nlsq_dropped_chunks`` entry in
    ``recovery_actions``).

``"non_finite_gradient"``, ``"line_search_stalled"``
    The out-of-core solver aborted.

``"unknown"``
    The route reported no status.

``"converged"`` does not mean that the fit describes the data. A static or
``laminar_flow`` fit that collapses onto a flat model, or loses its diffusion
term, is retried from other starting values on most routes, and the better fit is
kept. The sequential route, CMA-ES and in-memory fits with held scaling (such as
``per_angle_mode: constant``) have no such retry. Check
``quality_flag`` and ``recovery_actions``; see
:doc:`/user_guide/interpreting_results`.

What to do when convergence_status != 'converged'
-------------------------------------------------

1. Check :attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.recovery_actions`, a list of
   short tags, and the log.
2. Re-run with a larger evaluation budget. If ``chi_squared`` falls, the
   run was truncated; if it stays well above what your data quality
   justifies, check whether a bound is too tight.
3. Re-run with multistart enabled
   (``optimization.nlsq.multi_start.enable: true``; ``n_starts: 8`` is
   reasonable). The LHS multistart fights initial-condition sensitivity,
   which is by far the most common cause of ``max_iter``.
4. If multistart cannot rescue the fit, enable the CMA-ES escape
   (``optimization.nlsq.cmaes.enable: true``). Nothing triggers it
   automatically.

Multistart
----------

The multistart driver (:mod:`xpcsjax.optimization.nlsq.multistart`)
samples ``n_starts`` initial points from a Latin Hypercube over the
bounded parameter region, runs an
independent NLSQ fit from each one, and returns the best by cost under the
configured ``loss``. The run time is linear in
``n_starts``; for any non-trivial XPCS analysis this is essentially
always worth running.

The multistart is per-fit, not per-angle: in ``two_component``, each
start sets new initial physics values and runs the whole joint
multi-angle fit.

For ``laminar_flow``, ``sampling_strategy: mixed_latin_hypercube`` draws half of
the starts near your initial values. See :doc:`/examples/multistart_robust_fit`.

CMA-ES escape
-------------

The CMA-ES escape (:mod:`xpcsjax.optimization.nlsq.cmaes_wrapper`) is
opt-in and decided before the solve; a failed fit or multistart never
triggers it. In ``laminar_flow`` and static modes, ``cmaes.auto_select``
(default on) also skips it when the bounds' scale ratio is below
``scale_threshold``. CMA-ES is a
derivative-free global optimiser; it is slower than NLSQ by orders of
magnitude but is robust against landscapes that defeat trust-region
methods (very narrow valleys, near-degenerate parameter pairs, etc.).

A ``laminar_flow`` or static CMA-ES result is marked by
``device_info["method"] == "cmaes"``. Its covariance comes from a local
NLSQ solve (refinement or warm start), never from the CMA-ES ensemble, and
is ``NaN`` when there is none. ``two_component`` tags
``nlsq_diagnostics["global_escape"]``; a vector kept from the search has
``NaN`` covariance.

Anti-degeneracy controller
--------------------------

The anti-degeneracy controller is the five-layer system in
:mod:`xpcsjax.optimization.nlsq.anti_degeneracy_controller`. It is on
by default. Its layers (gating declared in ``_LAYER_GATES``):

1. **L1 — Per-Angle Reparameterization.** Collapse per-angle scaling
   onto a shared, identifiable parameterisation.
2. **L2 — Hierarchical Optimization.** Fits the physics with the
   per-angle scaling frozen, then the scaling (or the joint vector).
3. **L3 — Adaptive CV-based Regularization.** Coefficient-of-variation
   regularisation on the per-angle parameters.
4. **L4 — Gradient Collapse Monitoring.** Strictly diagnostic
   per-iteration (or post-solve fallback) gradient-ratio monitor.
5. **L5 — Shear-Sensitivity Weighting.** Up-weights data near the flow
   direction; gated to ``laminar_flow`` **only**.

Multistart re-launch and the CMA-ES escape are **separate** escape
mechanisms (described above), not controller layers. Which layers ran is
reported in ``nlsq_diagnostics``.

What goes on the result
-----------------------

:class:`xpcsjax.optimization.nlsq.results.OptimizationResult` carries these;
the diagnostic blocks can be ``None``:

* :attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.streaming_diagnostics` — streaming-route metadata.
* :attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.stratification_diagnostics` — chunk statistics of
  stratified routes.
* :attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.nlsq_diagnostics` — per-angle mode, active-layer,
  covariance and misfit flags.
* :attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.recovery_actions` — short route and retry tags.

Read these fields in concert when triaging a fit. See
:doc:`/user_guide/interpreting_results`.

Next: :doc:`/user_guide/interpreting_results` documents every field
on the result object in detail.
