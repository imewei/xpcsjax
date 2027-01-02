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
     - Fitted vector, scaling first. ``laminar_flow`` / static: per-angle
       contrasts, per-angle offsets, then the physics parameters (see
       `Parameter ordering`_). ``two_component``: names in
       ``nlsq_diagnostics["parameter_names"]``.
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
     - One of ``"converged"``, ``"max_iter"``, ``"failed"``, ``"partial"``,
       ``"non_finite_gradient"``, ``"line_search_stalled"`` (out-of-core loop
       aborts), ``"unknown"``.
   * - ``iterations``
     - int
     - Number of trust-region iterations, or of function evaluations on some
       routes.
   * - ``execution_time``
     - float
     - Wall-clock seconds for the fit. The timer runs around the solve, so a
       first call includes JIT compilation.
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
     - dict or ``None``
     - Streaming-route metadata; ``None`` elsewhere. See
       `The diagnostics dictionaries`_.
   * - ``stratification_diagnostics``
     - ``StratificationDiagnostics`` or ``None``
     - Chunk statistics of a stratified route; ``None`` elsewhere.
   * - ``nlsq_diagnostics``
     - dict or ``None``
     - Per-angle mode, anti-degeneracy layer flags, covariance flags and, for
       ``two_component``, per-angle detail.
   * - ``sigma_is_default``
     - bool
     - ``True`` if uncertainties were computed from a default
       :math:`\sigma`; ``False`` if data-driven. For ``two_component``,
       ``True`` if the data held neither ``sigma`` nor ``weights``.
   * - ``n_physics``
     - int or ``None``
     - Length of the trailing physics block of ``parameters`` when the route
       records it (heterodyne routes); ``None`` otherwise.

Convenience properties:

:attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.success`
    ``True`` iff ``convergence_status == "converged"``. It does not
    consult ``quality_flag`` -- a converged fit can still carry a
    ``"poor"`` quality flag, so inspect both.

:attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.message`
    A short human-readable summary suitable for logging or display.

Parameter ordering
------------------

``parameters``, ``uncertainties`` and the rows/columns of ``covariance`` share
one order, and it starts with the per-angle scaling, not the physics.

For ``laminar_flow`` and the static modes the vector is
``[contrast_0 … contrast_{n-1}, offset_0 … offset_{n-1}, <physics>]`` with
:math:`n` the number of fitted angles, whatever the per-angle mode (an
``averaged`` fit repeats its one contrast/offset pair across the :math:`n`
slots). The slots are in ascending-:math:`\phi` order, one per unique angle,
whatever the order of ``phi_angles_list``. The physics tail holds every physics parameter of the mode in registry
order, fixed ones included, regardless of the order or subset
``active_parameters`` lists. Do not zip the vector with
:meth:`~xpcsjax.config.ConfigManager.get_active_parameters`; name it from the
registry:

.. code-block:: python

   from xpcsjax.config.parameter_registry import AnalysisMode, get_param_names

   physics = get_param_names(AnalysisMode("laminar_flow"))
   n = (len(result.parameters) - len(physics)) // 2
   names = ([f"contrast_{i}" for i in range(n)]
            + [f"offset_{i}" for i in range(n)] + physics)
   for name, value, sigma in zip(names, result.parameters, result.uncertainties):
       print(f"{name:>20s} = {value:.4e} ± {sigma:.2e}")

The physics names are ``["D0", "alpha", "D_offset"]`` for
``static_isotropic`` and ``static_anisotropic`` and seven entries for
``laminar_flow``. :func:`xpcsjax.service.persist.save_results` applies the same
rule when it labels the saved parameters.

For ``two_component`` the layout depends on the per-angle mode; read the names
from ``result.nlsq_diagnostics["parameter_names"]``, and use
``result.physics_parameters`` / ``result.scaling_parameters`` when
``result.n_physics`` is set.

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

Which sigma each route divided by
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:math:`\chi^2` is only comparable between fits that divided by the same
:math:`\sigma`. The routes do not. ``device_info["sigma_basis"]`` records what
the route divided by, and ``sigma_source`` (in the ``fit_quality`` block that
CLI and GUI fits attach, so also in their ``nlsq_result.json``) repeats it.
``two_component`` records no ``sigma_basis``; its ``sigma_source`` is always
``"far_lag_estimate"`` (reduced :math:`\chi^2` is normalised by the far-lag
variance of the data, or is SSR / degrees of freedom if that estimate is
degenerate). The other labels are:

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
configured minimum up to 80 %, and ``"poor"`` below it. The corrections for unweighted fits
under `Quality flag triage`_ apply afterwards.

Quality flag triage
-------------------

The ``quality_flag`` of a ``laminar_flow`` or static fit is normally a coarse
summary of the reduced :math:`\chi^2` (``quality_flag_from_reduced_chi2`` in
``results.py``). The bands are on the :math:`\chi^2` scale of the route that
produced the fit, so read them together with ``sigma_source`` above. The number
of parameters at a bound does not enter the flag. Some routes override the bands:
the sequential route grades by how many angles succeeded, and a CMA-ES fit that
returned its starting point is ``"poor"``. So is an unweighted fit that explains
nothing, and any fit that lost its diffusion term. An unweighted ``"good"`` fit that
leaves a structured misfit is lowered to ``"marginal"`` (all three: see below). Other classifiers exist: a
``two_component`` fit that is graded by ``validation.py`` uses ``<= 2`` good and
``<= 5`` marginal (some of its joint routes grade from the solver's success
instead), and the multistart final bands are ``< 2`` and ``< 10``. The bands
below describe a fit graded by ``quality_flag_from_reduced_chi2`` with no override.

``"good"``
    Reduced :math:`\chi^2 < 1.5`.

``"marginal"``
    Reduced :math:`\chi^2 < 3.0`, or an unweighted fit with a lower value that leaves a
    structured misfit (``nlsq_diagnostics["structured_misfit"]``): check it before use.

``"poor"``
    Reduced :math:`\chi^2 \ge 3.0`, or not finite, or an unweighted fit that explains
    nothing, or a fit that lost its diffusion term. Do not use the parameter values for scientific reporting without
    re-inspecting the diagnostics.

``"unknown"``
    The route could not grade the fit: for example chunks were dropped from it
    (``NLSQWrapper``), the reduced :math:`\chi^2` was missing, or the data left no
    degrees of freedom on a route that reports that case explicitly.

Without measured errors, reduced :math:`\chi^2` is a mean squared misfit in c2 units
(or that number divided by the 0.01 placeholder squared), so even a flat line can
fall in the ``"good"`` band. A static or ``laminar_flow`` fit whose
``sigma_source`` shows no weighting is therefore ``"poor"``, with one logged
warning, when both of these hold (``flag_unexplained_fit`` in ``results.py``):

* its RMS misfit is at least 0.99 of the spread of the data about each angle's
  mean, so it does no better than a constant per angle;
* the least-squares solve left no usable covariance
  (``nlsq_diagnostics["covariance_is_placeholder"]``).

Such a result carries ``nlsq_diagnostics["explains_data"] = False``. One sign alone
does not change the label: a good fit to very noisy data has the first, and a fit
that describes the data but cannot separate its parameters has the second. A
CMA-ES result without a least-squares refinement has no covariance by design and
is not judged. The ratio can be higher than ``fit_quality.nrmse``, which measures
the spread over all angles together and so counts the offsets between them as
explained. ``two_component`` fits are not judged.

A static or ``laminar_flow`` fit can also lose only its diffusion term: the transport
rate :math:`D_0 t^\alpha + D_\mathrm{offset}` is at or below zero at every frame, where
the model replaces it by a tiny constant. ``D0``, ``alpha`` and ``D_offset`` then have no
effect on the model, although the shear term can still describe part of the data, so the
misfit rule above does not see it. When the solve also left no usable covariance, the fit
is ``"poor"``, with one logged warning that names the cause, and carries
``nlsq_diagnostics["diffusion_term_lost"] = True``. This rule also covers weighted fits,
because it does not depend on the size of :math:`\chi^2`. A fit in which only some frames
are clamped keeps its label: a truly negative ``D_offset`` does that to the first frames.
The rule cannot tell a failed fit from data that show no diffusion at all; in that case the
shear parameters can still be right, but ``D0``, ``alpha`` and ``D_offset`` are not measured.

The solver can also stop in a wrong minimum with a diffusion term that looks normal and
finite uncertainties. Neither rule above sees that, and the reduced :math:`\chi^2` of an
unweighted fit is far inside the ``"good"`` band. Such a fit leaves a structured residual,
so an unweighted static or ``laminar_flow`` fit labelled ``"good"`` becomes ``"marginal"``,
with one logged warning and ``nlsq_diagnostics["structured_misfit"] = True``, when both of
these hold (``fit_has_structured_misfit`` in ``results.py``):

* the RMS misfit is at least 5 times the point-to-point scatter of the residual itself
  (from the median mixed second difference between neighbouring points);
* it is at least 0.2 of the spread of the data about each angle's mean.

The mean of each row and column of the residual is removed first, so noise shared by a
whole frame and single outlier frames do not count, and the diagonal is left out. A fit that
is already ``"marginal"`` keeps its label and gets the key and the warning. The rule starts no
retry and no fallback. It also covers ``laminar_flow`` CMA-ES fits, whose shear weights are
not measured errors.

``"marginal"`` here means "check this fit", not "this fit failed": a model that misses about
0.2 of the spread gives the same sign even at the right parameters, for example one shared
contrast (``averaged`` mode) for angles whose contrasts differ by 30 % or more. Look at the residual maps and fit again from other
starting values; for ``laminar_flow``, multi-start can draw half of its starts near yours
(:doc:`/examples/multistart_robust_fit`). The absence of the key is no proof of a right minimum either: a wrong fit
whose misfit is small, or hidden by the noise, is not reported. The two limits were chosen on
synthetic data, not on measured data.

With ``use_adapter=True``, ``fit_nlsq_jax`` also tries the default wrapper when
the adapter fit explains nothing or lost its diffusion term. The wrapper can retry with scaling
estimated from the data and can use weights and settings the adapter ignored.
Check ``device_info["fallback_reason"]`` and the returned fit's ``sigma_source``.
If the wrapper also collapses, its result is labelled ``"poor"``. If it raises,
fails or drops data chunks, the original adapter fit is returned as ``"poor"``
with the failure recorded in ``device_info["wrapper_error"]``.

When no degrees of freedom are left, the outcome depends on the route and on how
the rows were counted: the result can be ``"unknown"``, or an infinite or finite
reduced :math:`\chi^2` graded by the bands above. Read ``reduced_chi_squared`` itself
before trusting the flag.

A fit that ran out of iterations (``convergence_status == "max_iter"``) keeps the
flag its :math:`\chi^2` earns, ``"good"`` included, so read ``convergence_status``
as well as the flag.

Always inspect ``recovery_actions`` when ``quality_flag`` is
``"marginal"``, ``"poor"``, or ``"unknown"``. The structured trail
tells you which intervention fired and what its outcome was.

Reading ``recovery_actions``
----------------------------

Most entries are short ``str`` tags naming one intervention, or the large-data
route that ran; some are notes from the sequential or chunked solver:

.. code-block:: python

   for action in result.recovery_actions:
       print(action)

On the standard route the flat-baseline retry uses data quantiles. Out-of-core,
stratified least squares and hybrid streaming make at most one extra solve on
the same route for either collapse. For gridded data they estimate contrast
and offset by least squares on up to four angles and the first 64 frames,
keeping supplied per-angle starts and held values. If the starting physics
has no diffusion term, the retry starts a free ``D_offset`` at zero when
the bounds permit. The solve keeps the configured bounds so it can fit a
negative ``D_offset``. A failed or partial retry is discarded. A hybrid streaming fit that did
not converge is not retried.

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
* ``"collapsed_fit_scaling_rescue"`` — the initial single-start fit collapsed
  onto a flat baseline (the two signs described under `Quality flag triage`_), so
  one extra solve ran from a new contrast/offset start and was adopted
  because it lowered the configured-loss cost.
* ``"collapsed_fit_scaling_rescue_kept_original"`` — the collapsed-fit scaling
  rescue ran but did not lower the configured-loss cost (or failed), so the
  original fit was kept.
* ``"lost_diffusion_rescue"`` — the fit lost its diffusion term (see
  `Quality flag triage`_) and a retry with a lower configured-loss cost was adopted. The
  retry starts at the starting physics with the contrast and offset that fit the data best
  there. On the standard in-memory route, if the first solve lost the term,
  one solve keeps ``D_offset`` from falling below
  zero (or below a negative starting value) and a second one releases that bound. If the
  scaling rescue above lost it, one solve runs with the configured bounds. A collapsed fit
  never costs more than two extra solves.
* ``"lost_diffusion_rescue_kept_original"`` — that retry did not lower the
  configured-loss cost (or failed), so the earlier fit was kept.
* ``"strategy_fallback_to_<strategy>"`` — the strategy router fell back
  to another strategy mid-fit (e.g. ``strategy_fallback_to_standard``).
* ``"chunked_gls_approximation: <note>"`` — the fit was solved by NLSQ's chunked
  GLS (1,000,000 or more points, or an explicit chunked strategy), which combines
  per-chunk optima; parameters and covariance can differ from a full-batch fit.
* ``"nlsq_dropped_chunks: <report>"`` — NLSQ's chunked solver (1,000,000 or
  more residual rows) left chunks out of the fit because they failed or had an
  unusable covariance. The result is ``"partial"`` (a single fit that is
  ``"failed"`` stays ``"failed"``; multi-start reports ``"partial"``) with
  ``quality_flag`` ``"unknown"`` and ``NaN`` uncertainties, except that a fixed
  parameter still reports 0.0 on a flagged single fit. Detection reads
  internals of nlsq 0.8.2; without them such a fit raises
  ``NLSQInternalsError``.

The trail is a plain ``list[str]``, append-only, and survives
serialisation, so it can be audited after the fact.

Far-lag noise scale (advisory)
------------------------------

Fits run through the CLI or the GUI attach the NRMSE block under
``result.nlsq_diagnostics["fit_quality"]``. That block also carries
``noise_scale``: per angle, how scattered the two-time matrix is far from the
diagonal and how scattered the fit residual is on the same cells. It is saved with
the other diagnostics (``nlsq_result.json`` under
``metadata.nlsq_diagnostics.fit_quality``, and the NPZ ``metadata_json``).
Undefined numbers are ``NaN`` in memory and ``null`` in the JSON.

The block is descriptive. It is never an input to a solve, a weight, a
``quality_flag``, the NRMSE or any other gate, and it is not the :math:`\sigma`
the fit divided by. A setup, import or assembly failure drops the ``noise_scale``
key; a failure computing one angle's series marks that series
``computation_failed``; a failure of the summary log line leaves the assembled
block intact. None of them changes any other key of ``fit_quality``.

What the block holds
~~~~~~~~~~~~~~~~~~~~

Fixed labels: ``basis`` is ``"far_lag_mad"``, ``triangle`` is
``"strict_upper"``, ``frame0_excluded`` is ``True`` and ``min_lag_rule`` is
``"lag>=max(1,N//2)"``. ``angles`` maps the row index of the angle (a string,
``"0"``, ``"1"``, ...) to one record:

``phi_deg``
    The angle of that row.

``data``
    The series for the observed matrix ``c2_exp``.

``residual``
    The series for ``c2_exp`` minus the fitted surface on the same grid, the
    surface the NRMSE uses.

``support``
    ``"common_finite"`` when both series use the cells that are finite in both
    arrays; ``"data_finite"`` when the residual is unavailable and the data
    series uses its own finite cells. When neither series was computed, the
    label records only the intended pairing: a ``memory_guard`` on a paired
    call reads ``"common_finite"`` with both series unavailable.

``residual_to_data_ratio``
    Residual scatter divided by data scatter, reported only when both series
    are ``"ok"`` and the quotient is finite (``NaN`` otherwise, including when
    the quotient overflows float64 although both series are ``"ok"``, for
    example a residual scatter of 1e300 over a data scatter of 1e-300). Below 1
    the residual scatter is smaller than the data scatter on the same cells,
    above 1 it is larger. The ratio does not say why.

Each series holds ``status``, ``scatter``, ``median``, ``n_cells`` (finite cells
used), ``n_excluded_nonfinite`` (cells of the support dropped because they were
not finite), ``block_mad_ratio`` and ``block_median_drift_over_scatter``. A
series that could not be computed holds only ``status`` (``"unavailable"``) and
``reason``. ``summary`` holds ``data_scatter_median`` and
``residual_scatter_median``, the medians over the angles whose series is
``"ok"`` (``NaN`` if none); they feed one INFO log line per fit.

The scatter of a series is

.. math::

   \text{scatter} \;=\; 1.4826 \cdot \operatorname{median}\bigl|x - \operatorname{median}(x)\bigr|

over the finite cells of the support, on the raw values (no detrending and no
subsampling).

Support
~~~~~~~

For an :math:`N \times N` matrix as loaded (after angle filtering, frame
trimming, symmetrisation and diagonal correction) the cutoff is
:math:`L = \max(1, N // 2)`. The support is the strict upper triangle with row
:math:`i \ge 1`, lag :math:`j - i \ge L` and :math:`j \le N - 1`. Frame 0 (the
first retained frame, index 0) is excluded, as are the diagonal band and the
lower triangle, which is never read. The support holds :math:`m(m+1)/2` cells
with :math:`m = \max(0, N - 1 - L)`: 190 cells at :math:`N = 40` and 12,497,500
at :math:`N = 10000`. There is no tunable parameter.

Five bands of the support, split by the waiting time :math:`s = i + j` so that
each holds about a fifth of the cells, give the two descriptive variation
numbers (the cut anti-diagonal belongs to the lower band):

``block_mad_ratio``
    Largest band scatter divided by the smallest.

``block_median_drift_over_scatter``
    Largest band median minus smallest band median, divided by the overall
    scatter.

Both are ``NaN`` unless the series is ``"ok"`` and every band holds at least 30
finite cells. The ratio is also ``NaN`` when the smallest band scatter is 0, and
both are ``NaN`` when a band median or scatter is not finite (values near the
float64 limit). Each is also ``NaN`` when its own quotient (largest over smallest
band scatter; band-median range over the overall scatter) overflows float64,
even if every band median and scatter is finite, so one can be ``NaN`` while the
other is finite.

Statuses and reasons
~~~~~~~~~~~~~~~~~~~~

``status`` of a series:

``"ok"``
    Scatter and median are finite and the scatter is above 0.

``"insufficient"``
    Fewer than 30 finite cells in the support (this includes any matrix with
    :math:`N < 3`, whose support is empty). The numbers are ``NaN``; the counts
    stay numeric. This takes precedence over ``"constant"`` and
    ``"degenerate"``.

``"constant"``
    Every retained cell is equal; the scatter is 0. The band numbers and
    ``residual_to_data_ratio`` are ``NaN``, as for ``"degenerate"``.

``"degenerate"``
    The scatter is 0 but the retained cells are not all equal (quantized or
    photon-starved data). The scatter is 0, the band numbers are ``NaN`` and
    ``residual_to_data_ratio`` is ``NaN``.

``"unavailable"``
    The series was not computed; ``reason`` says why.

``reason`` of an unavailable series, for either series:

``"shape_mismatch"``
    The observed matrix is not a square 2-D array (both series), or the fitted
    surface has a different shape from the data (residual only).

``"memory_guard"``
    The diagnostic budgets :math:`3 M \times 8` bytes plus O(:math:`N`) of
    working memory (:math:`M` is the support size) and that exceeds 1 GiB, which
    happens above about 18,900 frames. When the residual is available both
    series are marked; nothing is subsampled.

``"computation_failed"``
    The computation raised, the matrix has a complex or non-numeric dtype, or
    the overall median or scatter is not finite (values near the float64
    limit). When the residual series is in this state the data series is
    recomputed on its own finite cells (``support`` is ``"data_finite"``).

For the residual only:

``"evaluation_failed"``
    The fit-time model could not be evaluated for that angle. The data series
    is still reported.

``"pairing_unverified"``
    The row of the fitted surface could not be matched to its angle with
    certainty. The data series is still reported. See the note on
    ``two_component`` below.

``"no_finite_residual"``
    The fitted surface has the right shape but no cell of the support is
    finite in both arrays. The data series is then computed on its own finite
    cells (``support`` is ``"data_finite"``) and the ratio is ``NaN``.

For the homodyne family (``static_*`` and ``laminar_flow``) the evaluator maps
each row to its sorted angle slot, so the residual is always paired. For
``two_component`` the residual is reported only when ``phi_angles_list`` is
finite and strictly increasing; for any other order (unsorted, repeated or
non-finite angles) the residual is ``unavailable`` with reason
``"pairing_unverified"``, because the route may have restored the input order in
a layout this check cannot verify.

What the numbers can and cannot mean
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Data scatter is the scatter of the measured tail, not of the noise alone.
  Heterodyne and slowly decaying tails carry signal in the data series, so the
  data scatter can exceed the noise there.
* Residual scatter moves with model misfit (a residual that still holds the
  signal is larger) and with fit-absorbed noise (parameters that follow the
  noise make it smaller). Neither a ratio below 1 nor one above 1 identifies
  which.
* The bands differ in lag composition, so a large ``block_mad_ratio`` or
  ``block_median_drift_over_scatter`` is not evidence of non-stationarity by
  itself.
* These numbers are not the fit's :math:`\sigma`. They are not calibrated, and
  they must not be used to normalize :math:`\chi^2`; ``sigma_source`` and
  ``device_info["sigma_basis"]`` remain the record of what the fit divided by.

The diagnostics dictionaries
----------------------------

Three optional diagnostic blocks; any of them can be ``None``. None holds a
residual or trust-region history of the main solve.

``streaming_diagnostics``
~~~~~~~~~~~~~~~~~~~~~~~~~

Set by streaming routes of ``laminar_flow`` and static fits.

``stratification_diagnostics``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set by stratified routes. Holds chunk statistics (``n_chunks``,
``chunk_sizes``, ``chunk_balance``, ``angle_coverage``, timing, memory).

``nlsq_diagnostics``
~~~~~~~~~~~~~~~~~~~~

Flags and per-fit detail, such as ``per_angle_mode``,
``hierarchical_active``, ``regularization_active``, ``shear_weighting`` and
``covariance_is_placeholder``.

Per-angle results in heterodyne fits
------------------------------------

For ``two_component`` and ``heterodyne`` modes, :func:`xpcsjax.fit_nlsq`
still returns a **single** :class:`OptimizationResult` -- the joint fit
across all phi-angles. The per-angle detail is recorded under
``result.nlsq_diagnostics`` (e.g. ``chi2_per_angle``, the per-angle
scaling, and ``per_angle_mode``). Read the per-angle sum of squared
residuals with the helper in
:mod:`xpcsjax.optimization.nlsq.heterodyne_views`:

.. code-block:: python

   from xpcsjax.optimization.nlsq.heterodyne_views import per_angle_chi2

   result = xpcsjax.fit_nlsq(data, "heterodyne_config.yaml")
   chi2 = per_angle_chi2(result)          # one entry per phi stratum (all NaN on
                                          # hybrid streaming)
   for phi, c in zip(data["phi_angles_list"], chi2):
       print(f"  phi={phi:6.1f}  ssr={c:.3g}")

The headline parameters and uncertainties on ``result`` already describe
the joint fit; ``per_angle_chi2`` is the diagnostic for spotting which
strata fit worst.

If the config used :ref:`tied_parameters` to force two physics parameters
equal (``two_component`` only), ``result.nlsq_diagnostics["tied_parameters"]``
records the ``{child: parent}`` map. The child's entry in ``result.parameters``
and its uncertainty are copies of the parent's, not independent estimates —
check this key before treating a tied child's uncertainty as informative on
its own.

For a heterodyne fit that routes through hybrid streaming, check
``result.nlsq_diagnostics.get("covariance_is_placeholder")``. When ``True``,
``result.covariance`` / ``result.uncertainties`` were filled with ``NaN``
rather than a fabricated number — treat the fit's point estimate as usable
but its uncertainties as unavailable. On the L2 (``individual``
per-angle-mode) branch the covariance is :math:`2 s^2 H^{-1}` under
``loss: linear``, and a singular or indefinite Hessian gives ``NaN``, never
a pseudo-inverse. Under any other loss every branch reports a reweighted
Gauss-Newton covariance, with or without a data :math:`\sigma`. Under
``loss: linear`` the other branches keep the streaming solver's covariance
only if its entries are finite and every variance positive (a parameter
with an all-``NaN`` row and column is reported as ``NaN`` on its own); a missing or
rank-deficient covariance, a fit masked down to no data degrees of freedom, or
a fit that carries a data :math:`\sigma` (withheld until the streaming
covariance gets a rank check) gives ``NaN`` and sets the flag.

The same flag is emitted by the :math:`\geq 1\,\mathrm{M}`-point stratified-LS
path when the ``execute_layers`` L2 or L3 candidate was accepted: that branch
recomputes a Gauss-Newton covariance (:math:`s^2 (J^\top J)^{-1}`) from the
data-only Jacobian at the accepted solution. An accepted candidate that included
the L3 penalty under a loss other than ``linear`` gives an all-``NaN`` covariance
instead. The same recompute runs when the
solver returns no usable covariance. It reports NaN when :math:`J^\top J` is
singular or non-positive on the diagonal, or when the dense Jacobian would
exceed the memory budget. The one exception is a Jacobian whose only
dependency is the ``f0``/``f2`` pair: it gives a pseudo-inverse with the pair
listed in ``covariance_unidentified_parameters``. Any other rank deficiency
gives NaN only for the parameters in the Jacobian's null space; a parameter
whose coordinate axis is orthogonal to the null space keeps its uncertainty,
because its pseudo-inverse variance does not depend on the null directions.
The null-space parameters are named in a warning in the log. No parameter is
treated as estimable when the column norms differ so much that a coupling to
the null space could hide at round-off level.

Serialisation
-------------

The result object is a plain dataclass. Save it with
:func:`xpcsjax.service.persist.save_results`, which writes
``nlsq_result.json`` (summary), ``nlsq_result.npz`` (arrays plus
``metadata_json``), or both.

What to read next
-----------------

* :doc:`/user_guide/troubleshooting` — what to do when the result
  comes back with ``quality_flag`` of ``"marginal"`` or ``"poor"``.
* :doc:`/user_guide/nlsq_fitting` — the mechanics behind the
  diagnostics on the result.
