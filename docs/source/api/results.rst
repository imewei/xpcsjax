xpcsjax.optimization.nlsq.results
=================================

Dataclasses that describe the output of a fit.

.. currentmodule:: xpcsjax.optimization.nlsq.results

OptimizationResult
------------------

.. autoclass:: xpcsjax.optimization.nlsq.results.OptimizationResult
   :members:
   :no-special-members:



:func:`xpcsjax.optimization.nlsq.fit_nlsq` returns a single
``OptimizationResult`` for every analysis mode. Fields:

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - Field
     - Type
     - Meaning
   * - ``parameters``
     - ``np.ndarray``
     - Fitted vector. ``laminar_flow``/static: per-angle contrasts, per-angle
       offsets, then physics. ``two_component``: the layout depends on the
       per-angle mode; see ``nlsq_diagnostics["parameter_names"]``.
   * - ``uncertainties``
     - ``np.ndarray``
     - Per-parameter standard deviation from the covariance diagonal.
   * - ``covariance``
     - ``np.ndarray``
     - Full covariance matrix.
   * - ``chi_squared``
     - ``float``
     - Sum of squared residuals, divided by σ² where the route divides by σ.
   * - ``reduced_chi_squared``
     - ``float``
     - ``chi_squared / (n_data - n_params)``. On the ``laminar_flow`` routes
       that zero some residuals, ``n_data`` leaves those rows out, and the value
       is ``NaN`` if no degrees of freedom are left (see
       :doc:`/user_guide/interpreting_results`). ``two_component`` normalises
       by the far-lag noise variance instead.
   * - ``convergence_status``
     - ``str``
     - One of ``'converged'``, ``'max_iter'``, ``'failed'``, ``'partial'``,
       ``'non_finite_gradient'``, ``'line_search_stalled'``, ``'unknown'``.
   * - ``iterations``
     - ``int``
     - Number of NLSQ iterations used.
   * - ``execution_time``
     - ``float``
     - Wall-clock fit time in seconds.
   * - ``device_info``
     - ``dict[str, Any]``
     - Captured CPU / device metadata; useful for benchmarking.
   * - ``recovery_actions``
     - ``list[str]``
     - Short tags for the route or retries taken.
   * - ``quality_flag``
     - ``str``
     - One of ``'good'``, ``'marginal'``, ``'poor'``, ``'unknown'``. Set from
       ``reduced_chi_squared`` on most routes, then lowered for static and
       ``laminar_flow`` fits that fail a misfit check (see
       :doc:`/user_guide/interpreting_results`).
   * - ``streaming_diagnostics``
     - ``dict[str, Any] | None``
     - Streaming-route metadata, else ``None``.
   * - ``stratification_diagnostics``
     - ``StratificationDiagnostics | None``
     - Per-angle stratification metadata.
   * - ``nlsq_diagnostics``
     - ``dict[str, Any] | None``
     - Per-angle mode, active-layer and covariance flags. The misfit checks add
       ``explains_data`` (``False``), ``diffusion_term_lost`` or
       ``structured_misfit`` (``True``) only when they fire.
   * - ``sigma_is_default``
     - ``bool``
     - ``True`` when no per-point uncertainty was supplied (``sigma``, or
       ``weights`` for ``two_component``).
   * - ``n_physics``
     - ``int | None``
     - Length of the trailing physics block when the route records it
       (heterodyne routes); ``None`` otherwise.

Convenience properties:

.. code-block:: python

   result.success             # bool — True if convergence_status == 'converged'
   result.message             # str  — human-readable status summary
   result.physics_parameters  # trailing physics block (needs n_physics)
   result.scaling_parameters  # leading scaling block (needs n_physics)
   result.global_escape       # nlsq_diagnostics['global_escape'] or None

Fallback markers
----------------

.. autoclass:: xpcsjax.optimization.nlsq.results.UseSequentialOptimization



.. autoclass:: xpcsjax.optimization.nlsq.strategies.chunking.StratificationDiagnostics



NLSQResult (heterodyne internal container)
------------------------------------------

The heterodyne dispatch returns a single ``OptimizationResult`` (per-angle
detail under ``nlsq_diagnostics``). Internally, the heterodyne solver adapters
use a separate ``NLSQResult`` dataclass — physics-first ``[physics | contrast |
offset]`` — to carry each fit's parameters and diagnostics before they are
aggregated into that ``OptimizationResult``; see
:mod:`xpcsjax.optimization.nlsq.heterodyne_results` for the authoritative
dataclass definition.

Heterodyne-specific results
---------------------------

See :mod:`xpcsjax.optimization.nlsq.heterodyne_results` for the
heterodyne-side ``NLSQResult`` dataclass. The autodoc entry is on
:doc:`optimization`.
