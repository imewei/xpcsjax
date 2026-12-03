Interpreting results
====================

.. currentmodule:: xpcsjax


:func:`xpcsjax.optimization.nlsq.fit_nlsq` returns a single
:class:`xpcsjax.optimization.nlsq.results.OptimizationResult` for every analysis
mode (homodyne and heterodyne alike); for heterodyne the joint multi-angle fit
records its per-angle detail under ``nlsq_diagnostics``. This page documents that
result shape and explains what each field is useful for.

The result dataclass
--------------------

:class:`xpcsjax.optimization.nlsq.results.OptimizationResult` exposes:

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - Field
     - Type
     - Meaning
   * - ``parameters``
     - 1-D array
     - Fitted values for the active parameters, in registry order.
   * - ``uncertainties``
     - 1-D array
     - 1-:math:`\sigma` standard errors aligned with ``parameters``.
   * - ``covariance``
     - 2-D array
     - Full parameter covariance matrix; symmetric; positive
       semi-definite at convergence.
   * - ``chi_squared``
     - float
     - Total :math:`\chi^2` at the optimum.
   * - ``reduced_chi_squared``
     - float
     - :math:`\chi^2 / (N - p)` where :math:`N` is the number of
       residuals and :math:`p` the active parameter count.
   * - ``convergence_status``
     - str
     - One of ``"converged"``, ``"max_iter"``, ``"failed"``, ``"partial"``.
   * - ``iterations``
     - int
     - Number of trust-region iterations consumed.
   * - ``execution_time``
     - float
     - Wall-clock seconds for the fit (excluding compile).
   * - ``device_info``
     - dict
     - JAX device record (CPU only in v0.1).
   * - ``recovery_actions``
     - list[str]
     - Trail of interventions by the anti-degeneracy controller and
       fallback chain, as short string tags.
   * - ``quality_flag``
     - str
     - One of ``"good"``, ``"marginal"``, ``"poor"``, ``"unknown"``. See triage below.
   * - ``streaming_diagnostics``
     - dict
     - Strategy router decisions, hybrid-streaming chunking, memory
       accounting.
   * - ``stratification_diagnostics``
     - dict
     - Per-stratum chunk sizes, per-angle reparameterisation mode,
       dropped angles.
   * - ``nlsq_diagnostics``
     - dict
     - Residual history, Jacobian conditioning, trust-region size.
   * - ``sigma_is_default``
     - bool
     - ``True`` if uncertainties were computed from a default
       :math:`\sigma`; ``False`` if data-driven.

Two convenience properties are exposed:

:attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.success`
    ``True`` iff ``convergence_status == "converged"``. It does not
    consult ``quality_flag`` -- a converged fit can still carry a
    ``"poor"`` quality flag, so inspect both.

:attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.message`
    A short human-readable summary suitable for logging or display.

Parameter ordering
------------------

The order of entries in ``parameters``, ``uncertainties``, and the
rows/columns of ``covariance`` is the order returned by
:meth:`xpcsjax.config.ConfigManager.get_active_parameters`. Do not hard-code the
ordering — always derive it from the configuration:

.. code-block:: python

   from xpcsjax import ConfigManager
   cfg = ConfigManager("config.yaml")
   cfg.load_config()

   names = cfg.get_active_parameters()
   for name, value, sigma in zip(names, result.parameters, result.uncertainties):
       print(f"{name:>12s} = {value:.4e} ± {sigma:.2e}")

For ``static`` and ``static_isotropic`` modes, the order is
``["D0", "alpha", "D_offset"]``. For ``laminar_flow`` it extends to
seven entries. For ``two_component`` / ``heterodyne`` it is the
fourteen physics parameters returned by the registry, with per-angle
scaling handled separately by the per-angle reparameterisation layer.

If the config used :ref:`fixed_active_parameters` (``fixed_parameters`` /
``active_parameters``), or equal bounds, to freeze one or more physical
parameters, those entries are **not** dropped from ``result.parameters`` — they stay at
their configured value, in the same registry-order position, with zero
``uncertainties`` (a frozen constant, not an estimation failure) and a zero
row/column in ``result.covariance``. When no covariance was measured at all
(a failed fit, a global search, a placeholder) the matrix is ``NaN``
everywhere and the held uncertainty is still zero. Do not mistake a zero
uncertainty here for a well-constrained fit.

Reduced chi-squared interpretation
----------------------------------

The reduced statistic is:

.. math::

   \chi^2_\nu \;=\; \frac{\chi^2}{N - p}

where :math:`N` is the number of independent residuals included in
the fit and :math:`p` the active parameter count. A parameter fixed through
``fixed_parameters``, left out of ``active_parameters``, or given equal lower and
upper bounds is not estimated and is not counted. Some ``laminar_flow`` routes set
residuals to zero and leave those rows out of :math:`N`:

* stratified least squares and streaming: :math:`N` counts the rows off the
  diagonal whose :math:`\sigma` is finite and above 1e-10;
* the in-memory fit on angle-stratified data: the rows off the diagonal;
* out-of-core: the rows off the diagonal whose :math:`\sigma` is not ``+inf``.

On these routes, if :math:`N \le p` the value is ``NaN``, ``quality_flag`` is
``"unknown"`` and the covariance is a placeholder. The static modes count every
row.

Reading the value:

* :math:`\chi^2_\nu \approx 1` — the model fits the data to within the
  estimated noise. Default success criterion.
* :math:`\chi^2_\nu \gg 1` — the model is failing to explain features
  in the data. Could be a wrong analysis mode, a missing physics
  term, or systematic features at angles not handled by the chosen
  parameterisation.
* :math:`\chi^2_\nu \ll 1` — the uncertainties used in the residual
  weighting are overestimated, or the model is over-parameterised for
  the data.

If :attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.sigma_is_default` is ``True``, the :math:`\sigma` used in
the residual weighting was a default value and the absolute scale of
:math:`\chi^2_\nu` should be treated as advisory rather than
absolute. The ranking between fits is still meaningful.

Which :math:`\sigma` each route divided by
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:math:`\chi^2` is only comparable between fits that divided by the same
:math:`\sigma`. The routes do not. ``device_info["sigma_basis"]`` records what
the route divided by, and ``sigma_source`` in ``nlsq_result.json`` repeats it:

``"data"``
    The supplied :math:`\sigma`, point by point.

``"default_constant_0.01"``
    No :math:`\sigma` was supplied and the route divided by the 0.01
    placeholder. For one residual vector that multiplies the raw sum of
    squares by :math:`10^4`. Sequential per-angle, out-of-core, stratified
    least-squares, hybrid-streaming and CMA-ES fits do this. CMA-ES with shear weighting
    divides by the placeholder scaled per angle and reports
    ``"default_constant_0.01+shear_weights"``.

``"none_unweighted"``
    The route divided by nothing (no :math:`\sigma`, or unit weights from a
    direct caller): :math:`\chi^2` is the raw sum of squares. The standard
    in-memory route does this for a placeholder :math:`\sigma`.

``"data_uniform_dropped"``
    A :math:`\sigma` that is the same everywhere was supplied and the standard
    route dropped it before solving, so :math:`\chi^2` is the raw sum of
    squares, not the sum divided by :math:`\sigma^2`. The sequential route
    divides by the same array (``"data"``).

``"data_dropped"``
    A :math:`\sigma` that differs from point to point, even slightly, was supplied
    and the opt-in ``NLSQAdapter`` (``use_adapter=True``) ignored it, so
    :math:`\chi^2` is the raw sum of squares. A :math:`\sigma` that is the same
    everywhere is labelled ``"none_unweighted"`` (placeholder) or
    ``"data_uniform_dropped"``. ``fit_nlsq_jax`` logs a warning for a
    :math:`\sigma` the adapter drops, unless its values agree to within the
    standard route's uniformity test (relative 1e-5).

The factor above holds for the same residual vector only. Routes also differ
in which rows they leave out and in the parameters they land on (the sequential
route fits each angle alone and combines the results), so the raw sums of
squares of two routes can differ too: one dataset gave 0.0845 on the standard
route and about 0.155 on the sequential route (#110, cause not established).
Compare :math:`\chi^2` between fits on one route, or compare raw sums of
squares evaluated on the same rows.

Hybrid streaming divides by the same :math:`\sigma` as stratified least
squares (the per-row values when an angle repeats, else the grid), so its
label follows the same rules as that route.

Whether a uniform :math:`\sigma` should be dropped, or divided by, on every
route is not decided: it would change fit results (#110).

The sequential route sets ``quality_flag`` from the share of angles that were
solved (``device_info["quality_flag_basis"] == "angle_success_rate"``), not from
:math:`\chi^2_\nu`: ``"good"`` above 80 % of angles, ``"marginal"`` from the
configured minimum up to 80 %, and ``"poor"`` below it.

Quality flag triage
-------------------

The ``quality_flag`` of a ``laminar_flow`` or static fit is normally a coarse
summary of the reduced :math:`\chi^2` (``quality_flag_from_reduced_chi2`` in
``results.py``). The bands are on the :math:`\chi^2` scale of the route that
produced the fit, so read them together with ``sigma_source`` above. The number
of parameters at a bound does not enter the flag. Some routes override the bands:
the sequential route grades by how many angles succeeded, and a CMA-ES fit that
returned its starting point is ``"poor"``. Other classifiers exist: a
``two_component`` fit that is graded by ``validation.py`` uses ``<= 2`` good and
``<= 5`` marginal (some of its joint routes grade from the solver's success
instead), and the multistart final bands are ``< 2`` and ``< 10``. The bands
below describe a fit graded by ``quality_flag_from_reduced_chi2`` with no override.

``"good"``
    Reduced :math:`\chi^2 < 1.5`.

``"marginal"``
    Reduced :math:`\chi^2 < 3.0`.

``"poor"``
    Reduced :math:`\chi^2 \ge 3.0`, or not finite (the standard route and the
    adapter report ``inf`` when no degrees of freedom are left on a static fit; the
    out-of-core route instead divides by at least one degree of freedom, so it grades
    a finite number). Do not use the parameter values for
    scientific reporting without re-inspecting the diagnostics.

``"unknown"``
    On a ``laminar_flow`` fit, no degrees of freedom were left from the
    observed rows. On any fit graded by ``NLSQWrapper``, chunks were dropped
    from the fit. On a ``two_component`` fit, the reduced :math:`\chi^2` was
    missing or the masked data left no degrees of freedom. A static fit with no degrees of
    freedom on the standard route or the adapter is ``"poor"``, not ``"unknown"``.

A fit that ran out of iterations (``convergence_status == "max_iter"``) keeps the
flag its :math:`\chi^2` earns, ``"good"`` included, so read ``convergence_status``
as well as the flag.

Always inspect ``recovery_actions`` when ``quality_flag`` is
``"marginal"``, ``"poor"``, or ``"unknown"``. The structured trail
tells you which intervention fired and what its outcome was.

Reading ``recovery_actions``
----------------------------

Each entry is a short ``str`` tag naming one intervention:

.. code-block:: python

   for action in result.recovery_actions:
       print(action)

Typical tags are:

* ``"detected_parameter_stagnation"`` — the controller saw the solver
  stall.
* ``"stagnation_after_all_retries"`` — retries did not break the stall.
* ``"retry_non_finite_covariance"``, ``"retry_non_positive_variance"`` — a
  retry started because the covariance was unusable.
* ``"unusable_covariance_after_all_retries"`` — the retries ran out without
  an acceptable fit.
* ``"retry_raised_<error_type>"`` — a retry raised, and an earlier fit with
  unknown covariance was kept.
* ``"strategy_fallback_to_<strategy>"`` — the strategy router fell back
  to another strategy mid-fit (e.g. ``strategy_fallback_to_out_of_core``).
* ``"nlsq_dropped_chunks: <report>"`` — NLSQ's chunked solver (1,000,000 or
  more residual rows) left chunks out of the fit because they failed or had an
  unusable covariance. The result is ``"partial"`` (a single fit that is
  ``"failed"`` stays ``"failed"``; multi-start reports ``"partial"``) with
  ``quality_flag`` ``"unknown"`` and ``NaN`` uncertainties, except that a fixed
  parameter still reports 0.0 on a flagged single fit. Detection reads
  internals of nlsq 0.8.1; without them such a fit raises
  ``NLSQInternalsError``.

The trail is a plain ``list[str]``, append-only, and survives
serialisation, so it can be audited after the fact.

The diagnostics dictionaries
----------------------------

Three structured diagnostic blocks are attached to every result.

``streaming_diagnostics``
~~~~~~~~~~~~~~~~~~~~~~~~~

Routing-time decisions:

* Strategy tag chosen by ``select_nlsq_strategy``.
* RAM budget at decision time vs. estimated working-set size.
* Chunking layout for hybrid-streaming and out-of-core strategies.

This block is the first place to look when you suspect the wrong
strategy was selected (for example, an in-memory fit that is much
slower than expected; or a hybrid-streaming fit on a small dataset).

``stratification_diagnostics``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Per-stratum bookkeeping:

* Number of phi-angle strata.
* Effective parameter dimension after per-angle reparameterisation.
* Any phi angles dropped by the filter.

For heterodyne fits this block is essentially mandatory reading.

``nlsq_diagnostics``
~~~~~~~~~~~~~~~~~~~~

Solver-level traces:

* Residual norm history per iteration.
* Trust-region size history.
* Final Jacobian conditioning.
* Termination reason as reported by the underlying NLSQ solver.

A monotonically decreasing residual that ran out of iterations is a
strong signal to raise ``max_iterations``. A residual that plateaus
high is a strong signal to check bounds and/or the analysis mode.

Per-angle results in heterodyne fits
------------------------------------

For ``two_component`` and ``heterodyne`` modes, :func:`xpcsjax.fit_nlsq`
still returns a **single** :class:`OptimizationResult` -- the joint fit
across all phi-angles. The per-angle detail is recorded under
``result.nlsq_diagnostics`` (e.g. ``chi2_per_angle``, the per-angle
scaling, and ``per_angle_mode``). Read the per-angle reduced
:math:`\chi^2` with the helper in
:mod:`xpcsjax.optimization.nlsq.heterodyne_views`:

.. code-block:: python

   from xpcsjax.optimization.nlsq.heterodyne_views import per_angle_chi2

   result = xpcsjax.fit_nlsq(data, "heterodyne_config.yaml")
   chi2 = per_angle_chi2(result)          # one entry per phi stratum
   for phi, c in zip(data["phi_angles_list"], chi2):
       print(f"  phi={phi:6.1f}  reduced_chi2={c:.3g}")

The headline parameters and uncertainties on ``result`` already describe
the joint fit; ``per_angle_chi2`` is the diagnostic for spotting which
strata fit worst.

If the config used :ref:`tied_parameters` to force two physics parameters
equal (``two_component`` only), ``result.nlsq_diagnostics["tied_parameters"]``
records the ``{child: parent}`` map. The child's entry in ``result.parameters``
and its uncertainty are copies of the parent's, not independent estimates —
check this key before treating a tied child's uncertainty as informative on
its own.

For a heterodyne fit that routes through the hybrid-streaming L2
(``individual`` / Fourier per-angle-mode) branch, check
``result.nlsq_diagnostics.get("covariance_is_placeholder")``. When ``True``,
the Hessian-based covariance computation failed (or was non-PSD) and
``result.covariance`` / ``result.uncertainties`` were filled with ``NaN``
rather than a fabricated number — treat the fit's point estimate as usable
but its uncertainties as unavailable. When ``False`` or absent, the
covariance is a real Gauss-Newton estimate (:math:`2\sigma^2 H^{-1}`, with a
pseudo-inverse fallback on a singular Hessian).

The same flag is emitted by the :math:`\geq 1\,\mathrm{M}`-point stratified-LS
path when the ``execute_layers`` L2 hierarchical candidate was accepted: that
branch recomputes a Gauss-Newton covariance (:math:`s^2 (J^\top J)^{-1}`) from
the data-only Jacobian at the L2 solution. The same recompute runs when the
solver returns no usable covariance. It reports NaN when :math:`J^\top J` is
singular or non-positive on the diagonal, or when the dense Jacobian would
exceed the memory budget. The one exception is a Jacobian whose only
dependency is the ``f0``/``f2`` pair: it gives a pseudo-inverse with the pair
listed in ``covariance_unidentified_parameters``. Any other rank deficiency
gives NaN, because a pseudo-inverse would report zero variance along the
unidentified direction.

Serialisation
-------------

The result object is a plain dataclass: every field is a JSON-friendly
scalar, array, or nested ``dict`` of the same. The convenience
``save`` helpers documented in the module docstring write the
parameters, uncertainties, and diagnostics to a structured directory
of JSON and NumPy ``.npy`` files suitable for downstream analysis and
plotting. Avoid serialising with arbitrary-object formats; the JSON +
``.npy`` layout is the supported on-disk contract.

What to read next
-----------------

* :doc:`/user_guide/troubleshooting` — what to do when the result
  comes back with ``quality_flag`` of ``"marginal"`` or ``"poor"``.
* :doc:`/user_guide/nlsq_fitting` — the mechanics behind the
  diagnostics on the result.
