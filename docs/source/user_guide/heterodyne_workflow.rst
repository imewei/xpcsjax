Heterodyne workflow
===================

.. currentmodule:: xpcsjax


The heterodyne pipeline fits the two-component XPCS model
(``analysis_mode: two_component`` or its alias ``"heterodyne"``)
against multi-angle two-time correlation data. It differs from the
homodyne pipeline in three places:

1. The parameter set is much larger — fourteen physics parameters
   plus two scaling parameters per angle.
2. Per-angle scaling is collapsed onto a small, shared set of
   parameters via the xpcsjax per-angle reparameterisation layer,
   making the multi-angle problem identifiable.
3. :func:`xpcsjax.optimization.nlsq.fit_nlsq` returns a single
   :class:`xpcsjax.optimization.nlsq.results.OptimizationResult` (as for
   homodyne); the joint fit's per-angle reduced :math:`\chi^2` is recorded
   under ``result.nlsq_diagnostics['chi2_per_angle']``, and the per-angle
   scaling is reconstructed mode-agnostically with
   :func:`xpcsjax.optimization.nlsq.heterodyne_views.reconstruct_per_angle_scaling`
   (the raw scaling diagnostics keys are mode-suffixed, so prefer the helper).

The two-function path
---------------------

The public-API surface is identical to homodyne:

.. code-block:: python

   import xpcsjax

   data = xpcsjax.load_xpcs_data("heterodyne_config.yaml")
   result = xpcsjax.fit_nlsq(data, "heterodyne_config.yaml")

   print(f"joint reduced chi2={result.reduced_chi_squared:.3f}  "
         f"status={result.convergence_status}")

As for homodyne, ``result`` is a single ``OptimizationResult`` for the
joint multi-angle fit. The per-angle detail lives under
``result.nlsq_diagnostics`` — read the per-stratum reduced
:math:`\chi^2` with the helper in
:mod:`xpcsjax.optimization.nlsq.heterodyne_views`:

.. code-block:: python

   from xpcsjax.optimization.nlsq.heterodyne_views import per_angle_chi2

   for phi, c in zip(data["phi_angles_list"], per_angle_chi2(result)):
       print(f"phi={phi:6.1f} deg  reduced chi2={c:.3f}")

The per-angle order matches ``phi_angles_list`` in the loaded data
dictionary.

The two-component physics model
-------------------------------

The two-component (``two_component``) and heterodyne
(``heterodyne``) modes share a single physics kernel. There are
fourteen physics parameters in total, conceptually grouped as:

* **Component 1 dynamics.** Three parameters describing the first
  diffusion process (``D0_1``, ``alpha_1``, ``D_offset_1`` or their
  registry equivalents).
* **Component 2 dynamics.** Three parameters describing the second
  process.
* **Coupling and amplitude.** Parameters controlling the relative
  weight of the two components and any cross-coupling required by the
  experimental geometry.
* **Reference-beam terms.** Parameters that arise from the heterodyne
  reference field (zero in the strict homodyne limit).
* **Per-angle scaling.** Two scaling parameters (typically
  ``contrast`` and ``offset``) that, before reparameterisation, would
  exist independently at every phi angle.

The fourteen-count covers everything except the per-angle scaling,
which is handled separately by the per-angle reparameterisation layer.

The authoritative ordering for the fourteen physics parameters lives
in the parameter registry under :mod:`xpcsjax.config.parameter_registry`
and is accessible through
:meth:`xpcsjax.config.ConfigManager.get_active_parameters`. Always derive your
``initial_parameters.values`` length from that list rather than
hard-coding ``14`` or ``16``.

``fixed_parameters`` and ``active_parameters`` (see
:ref:`fixed_active_parameters`) work the same way here to freeze one of
the fourteen physics parameters or narrow which of them vary, and are
honored on every heterodyne execution tier (in-memory joint fit,
hybrid-streaming, and stratified-LS). They compose with ``tied_parameters``
below. ``fixed_parameters`` also accepts ``contrast`` and ``offset`` here and
holds the value for every angle; ``active_parameters`` does not hold scaling.

Per-angle reparameterisation for multi-angle fits
-------------------------------------------------

The naive per-angle scaling parameterisation has two free parameters
per phi angle. For a dataset with, say, 36 angles that is 72 extra
free parameters — far more than the data can constrain. xpcsjax
collapses these onto a small, shared set of parameters selected by the
``per_angle_mode`` setting (``constant`` / ``averaged`` / ``individual``,
with ``auto`` resolving to ``averaged`` or ``individual`` by angle count).

This reparameterisation is implemented in
:mod:`xpcsjax.optimization.nlsq.per_angle_mode`
(:class:`~xpcsjax.optimization.nlsq.per_angle_mode.PerAngleScalingPlan`,
resolved by
:func:`~xpcsjax.optimization.nlsq.per_angle_mode.resolve_per_angle_mode`)
and is enabled automatically for multi-angle heterodyne fits when the
configuration permits. The benefits are:

* The effective parameter dimension stays manageable regardless of
  how many phi angles the dataset has.
* The fitted contrast and offset are shared (``averaged``) or fixed
  (``constant``) rather than a swarm of weakly constrained per-angle
  point estimates.
* Convergence is dramatically more robust than in the ``individual``
  parameterisation, which is essentially degenerate for large
  :math:`N_\phi`.

The mode is controlled by the ``per_angle_mode`` field of the
``optimization.nlsq.anti_degeneracy`` block in the YAML, e.g.:

.. code-block:: yaml

   optimization:
     nlsq:
       max_iterations: 2000
       tolerance: 1.0e-8
       anti_degeneracy:
         per_angle_mode: auto

The ``auto`` default is sensible for typical datasets; only override it
(``constant`` / ``averaged`` / ``individual``) if you have a specific
reason — for example, freezing scaling from quantiles (``constant``) or
forcing fully per-angle scaling (``individual``).

Single-angle fits
-----------------

If the dataset contains a single phi angle, the per-angle
reparameterisation collapses to "constant contrast, constant offset",
i.e. the two scaling parameters revert to ordinary unknowns. The fit
proceeds as a sixteen-parameter problem at that one angle (fourteen
under ``per_angle_mode: constant``, which freezes the quantile estimates)
and still returns a single ``OptimizationResult``:

.. code-block:: python

   result = xpcsjax.fit_nlsq(single_angle_data, "single_angle_config.yaml")
   print(result.reduced_chi_squared)

Multi-angle fits
----------------

In the more common multi-angle case, the strata are defined by the
phi-angle filter (see :doc:`/user_guide/data_loading`). The optimiser
walks the strata in the order they appear in the data dictionary and
returns a single :class:`xpcsjax.optimization.nlsq.results.OptimizationResult`.
Its ``nlsq_diagnostics`` records each stratum's chi-squared under
``chi2_per_angle``; the per-angle scaling is stored under mode-suffixed keys,
so reconstruct it with
:func:`~xpcsjax.optimization.nlsq.heterodyne_views.reconstruct_per_angle_scaling`
rather than reading raw keys. The 14 physics parameters are shared across
strata, while the per-angle scaling is allowed to vary.

A complete heterodyne example
-----------------------------

A starter heterodyne YAML:

.. code-block:: yaml

   analysis_mode: two_component

   experimental_data:
     data_file_name: heterodyne_dataset.h5

   analyzer_parameters:
     dt: 0.05
     start_frame: 1
     end_frame: 1500
     scattering:
       wavevector_q: 0.015
     geometry:
       stator_rotor_gap: 1.0e-3

   initial_parameters:
     parameter_names:
       # reference transport (3) + sample transport (3)
       - D0_ref
       - alpha_ref
       - D_offset_ref
       - D0_sample
       - alpha_sample
       - D_offset_sample
       # relative velocity field (3)
       - v0
       - v_beta
       - v_offset
       # sample-fraction kinetics (4) + flow angle (1)
       - f0
       - f1
       - f2
       - f3
       - phi0_het

     values: [1.0e4, 0.0, 0.0, 1.0e4, 0.0, 0.0, 1.0e3, 1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]

     # per-angle contrast/offset are configured separately, not appended here
     per_angle_scaling:
       contrast: null
       offset: null

   parameter_space:
     bounds:
       # one {name, min, max} entry per parameter above; see
       # xpcsjax/config/templates/xpcsjax_two_component.yaml for the full
       # registry-matched set
       - {name: D0_sample, min: 1.0e1, max: 1.0e6}
       - {name: alpha_sample, min: -2.0, max: 2.0}
       # ...

   optimization:
     nlsq:
       max_iterations: 2000
       tolerance: 1.0e-8

And a driver script:

.. code-block:: python

   import xpcsjax

   from xpcsjax.optimization.nlsq.heterodyne_views import per_angle_chi2

   data = xpcsjax.load_xpcs_data("heterodyne_config.yaml")
   result = xpcsjax.fit_nlsq(data, "heterodyne_config.yaml")

   print(f"joint fit: status={result.convergence_status}  "
         f"quality={result.quality_flag}  "
         f"reduced chi2={result.reduced_chi_squared:.3f}")

   # Per-angle reduced chi-squared spots which strata fit worst.
   for phi, c in zip(data["phi_angles_list"], per_angle_chi2(result)):
       print(f"  phi={phi:6.1f}  reduced_chi2={c:.3f}")

When to dig into per-stratum results
------------------------------------

A heterodyne fit is healthy when the joint ``quality_flag`` is
``"good"`` (or ``"marginal"``), ``convergence_status == "converged"``,
and the per-angle reduced :math:`\chi^2` (``per_angle_chi2``) values are
close to unity. Triage by stratum:

* If only a handful of strata have a high reduced :math:`\chi^2`,
  suspect the underlying data quality at those phi angles (beam-stop,
  detector defects).
* If most strata fit poorly, the configuration itself is likely
  mis-specified — check bounds, initial values, and the active
  parameter list (see :doc:`/user_guide/analysis_modes`).
* If every stratum's reduced :math:`\chi^2` is uniformly far from
  unity, the model family is probably wrong for the data — consider
  whether ``two_component`` is the appropriate analysis mode in the
  first place.

See :doc:`/user_guide/interpreting_results` for the full triage
playbook.

Configuration nesting
---------------------

Heterodyne-specific knobs live under ``optimization.nlsq`` in the YAML
to keep the schema unified with homodyne:

.. code-block:: yaml

   optimization:
     nlsq:
       max_iterations: 2000
       tolerance: 1.0e-8
       multi_start:
         n_starts: 8
       anti_degeneracy:
         enable: true
         per_angle_mode: auto

Any keys not understood by the heterodyne adapter are forwarded
verbatim to the underlying NLSQ solver. The strategy router (see
:doc:`/user_guide/nlsq_fitting`) makes its decision on a per-stratum
basis, so a single fit can mix in-memory and stratified-LS strategies
across phi-angle groups.

Tying reference and sample parameters together
-----------------------------------------------

The two-component model fits a reference transport term
(``D0_ref``/``alpha_ref``/``D_offset_ref``) and a sample transport term
(``D0_sample``/``alpha_sample``/``D_offset_sample``) independently by
default. Some experiments call for forcing one or more of these pairs to be
numerically equal — e.g. a reference beam known to share the sample's bulk
diffusion coefficient:

.. code-block:: yaml

   analysis_mode: two_component

   initial_parameters:
     values: [...]  # D0_ref's own entry is still required but is
                     # overwritten by the tie at load time
     tied_parameters:
       D0_ref: D0_sample

This is real joint-optimizer coupling, not a manual "fit, copy the value,
refit" workaround: ``D0_ref`` tracks ``D0_sample``'s live value on every
residual evaluation, so the gradient the solver sees already reflects the
constraint. The fitted result reports ``D0_ref`` at the same value and
uncertainty as ``D0_sample``, and ``result.nlsq_diagnostics["tied_parameters"]``
records ``{"D0_ref": "D0_sample"}`` so downstream code can tell the two
apart. See :ref:`tied_parameters` for the full validation rules (which
parameter pairs are eligible, how conflicts with ``active_parameters`` are
resolved) and the one router this feature does not touch.

Where to look next
------------------

* :doc:`/user_guide/nlsq_fitting` — strategy selection, bounds,
  parameter transforms, multistart and CMA-ES escape.
* :doc:`/user_guide/interpreting_results` — meaning of every field
  on the result, plus the per-angle diagnostics.
