Quickstart
==========

This page walks through the smallest end-to-end fit. It assumes you've
followed :doc:`installation`.

The whole API for a basic fit is two functions:

.. code-block:: python

   from xpcsjax import load_xpcs_data, fit_nlsq

   data   = load_xpcs_data("config.yaml")
   result = fit_nlsq(data, "config.yaml")

That's the same shape :func:`xpcsjax.data.xpcs_loader.load_xpcs_data` is documented with in its
own docstring, and :func:`xpcsjax.optimization.nlsq.fit_nlsq` is the single dispatch entry point
for both homodyne and heterodyne modes.

Step 1 — Configuration
----------------------

xpcsjax reads YAML configs that mirror the upstream homodyne / heterodyne
schema. A minimal homodyne config looks like:

.. code-block:: yaml

   # config.yaml
   analysis_mode: static_isotropic        # also: static_anisotropic | laminar_flow | two_component

   experimental_data:
     data_file_name: experiment.h5
     data_folder_path: /path/to/data

   analyzer_parameters:
     dt: 0.001                            # time step [s]
     start_frame: 1
     end_frame: 999
     frame_step: 1                        # must be 1
     time_unit: "seconds"                 # must be "seconds"
     scattering:
       wavevector_q: 0.0237               # [Å⁻¹]
     geometry:
       stator_rotor_gap: 2.0e+6            # [Å]

   initial_parameters:
     parameter_names: [D0, alpha, D_offset]
     values: [1.0e+3, 0.0, 1.0e+1]     # D0 and D_offset in Å²/s

   parameter_space:
     bounds:
       - {name: D0,       min: 1.0,  max: 1.0e+6}
       - {name: alpha,    min: -2.0, max: 2.0}
       - {name: D_offset, min: 0.0,  max: 1.0e+4}

   optimization:
     nlsq:
       max_iterations: 200

See :doc:`user_guide/configuration` for the full schema including heterodyne
parameters (``two_component`` mode adds 14 physics parameters and 2 scaling
parameters).

Step 2 — Load data
------------------

.. code-block:: python

   >>> from xpcsjax import load_xpcs_data
   >>> data = load_xpcs_data("config.yaml")
   >>> sorted(data.keys())
   ['_degraded', 'c2_exp', 'phi_angles_list', 't1', 't2', 'wavevector_q_list']

The loader returns a dictionary with five data keys, plus ``_degraded``, which
flags a load that fell back or failed validation:

* ``wavevector_q_list`` — 1-D array of q-values (Å⁻¹).
* ``phi_angles_list`` — 1-D array of detector φ angles (degrees).
* ``t1``, ``t2`` — time arrays for the correlation matrices.
* ``c2_exp`` — the experimental ``g2`` stack. Shape ``(n_phi, n_time, n_time)``
  also for a single angle.

You can also pass the configuration as a dict with the same sections as the
YAML file, including every instrument setting:

.. code-block:: python

   data = load_xpcs_data(config_dict=cfg_dict)

Step 3 — Run the fit
--------------------

.. code-block:: python

   >>> from xpcsjax import fit_nlsq
   >>> result = fit_nlsq(data, "config.yaml")

The second argument can be a path *or* a pre-built
:class:`~xpcsjax.config.ConfigManager`. Passing the path is the common case
and re-uses the same YAML you used to load the data; the wrapper instantiates
``ConfigManager`` internally.

Every mode returns a single
:class:`~xpcsjax.optimization.nlsq.results.OptimizationResult`:

* **Homodyne** (``static_isotropic``, ``static_anisotropic``, ``laminar_flow``):
  the fitted physics + per-angle scaling.
* **Heterodyne** (``two_component``): the joint multi-angle fit, with per-angle
  detail (``chi2_per_angle``) under ``result.nlsq_diagnostics``. Get the
  per-angle contrast and offset from
  :func:`~xpcsjax.optimization.nlsq.heterodyne_views.reconstruct_per_angle_scaling`.

This is the verbatim dispatch contract in :func:`xpcsjax.optimization.nlsq.fit_nlsq`.

Step 4 — Inspect the result
---------------------------

For the homodyne path:

.. code-block:: python

   >>> result.parameters             # contrast, offset per angle, then physics
   array([0.31, 1.0, 2.52e+03, -0.198, 25.1])
   >>> result.uncertainties          # std-devs from covariance diagonal
   array([4.4e-05, 4.9e-05, 18.2, 1.1e-03, 18.5])
   >>> result.chi_squared            # sum of squared residuals
   12.5
   >>> result.reduced_chi_squared    # χ² / (n_data − n_params)
   1.25e-05
   >>> result.convergence_status     # 'converged', 'max_iter', 'failed', 'partial', ...
   'converged'
   >>> result.iterations
   13
   >>> result.success                # bool property
   True

The fit is unweighted unless the data carries ``sigma``, so the reduced χ² follows
the noise level of the data; do not compare it with 1.

The full field list — including diagnostics like ``device_info``,
``recovery_actions``, ``quality_flag``, ``streaming_diagnostics``,
``stratification_diagnostics``, ``nlsq_diagnostics``, and ``sigma_is_default``
— is in :class:`~xpcsjax.optimization.nlsq.results.OptimizationResult`.

Step 5 — What just happened?
----------------------------

The single :func:`~xpcsjax.optimization.nlsq.fit_nlsq` call ran the full xpcsjax NLSQ pipeline:

1. **ConfigManager** loaded and validated the YAML, normalised the analysis
   mode, and produced bounds + initial parameters from the registry.
2. **Strategy selection** — :func:`xpcsjax.optimization.nlsq.select_nlsq_strategy`
   consulted the dataset size, available RAM, and parameter count to pick between
   the in-memory, stratified, streaming, or out-of-core paths.
3. **Anti-degeneracy layers** guard against the well-known XPCS parameter
   degeneracies. Which of the five run depends on the path; a small in-memory
   fit runs no Layer 2, 3 or 5. See :doc:`advanced/anti_degeneracy`.
4. **NLSQ** ran the trust-region (Levenberg–Marquardt) solve via the JIT
   ``CurveFit`` cache. xpcsjax never calls NLSQ's higher-level ``fit()``
   wrapper.
5. **CMA-ES escape** — config-gated: homodyne's ``cmaes.enable`` additionally
   requires the parameter bounds' scale ratio to exceed a static threshold
   (default 1000) before engaging; heterodyne's flat ``enable_cmaes`` has no
   such check — the flag alone decides. Either way it is decided before the
   trust-region solve runs, not triggered by a runtime plateau; see
   :doc:`advanced/cma_es_escape`.
6. **Result builder** packed parameters, covariance, χ², and diagnostics
   into a single :class:`~xpcsjax.optimization.nlsq.results.OptimizationResult`
   (every mode, heterodyne included; heterodyne per-angle detail lives
   under ``result.nlsq_diagnostics``).

For deeper coverage of any one of those, follow the links above or read
:doc:`user_guide/nlsq_fitting`.

Next steps
----------

* :doc:`user_guide/homodyne_workflow` — full homodyne example with shear flow.
* :doc:`user_guide/heterodyne_workflow` — multi-angle heterodyne with per-angle
  reparameterisation.
* :doc:`examples/index` — worked end-to-end scripts.
* :doc:`api/public` — every public symbol with full signatures.
