Basic Homodyne Fit (Static Isotropic)
=====================================

.. currentmodule:: xpcsjax


This page works through a minimal homodyne XPCS fit in the
``static_isotropic`` analysis mode, whose physical model has three
parameters: ``D0``, ``alpha``, and ``D_offset`` (plus a contrast and offset for
each selected angle). The goal is to exercise
the public API end-to-end on a small problem and show how to read the
:class:`~xpcsjax.optimization.nlsq.results.OptimizationResult` that
comes back.

Configuration
-------------

xpcsjax is configuration-driven. The same YAML document is consumed by
:func:`~xpcsjax.data.xpcs_loader.load_xpcs_data`,
:class:`~xpcsjax.config.ConfigManager`, and
:func:`~xpcsjax.optimization.nlsq.fit_nlsq`. A minimal static-isotropic config looks like
this:

.. code-block:: yaml

    # config_static_isotropic.yaml
    analysis_mode: static_isotropic

    experimental_data:
      data_folder_path: ./data/
      data_file_name: example_c2.npz
      phi_angles_path: ./data/

    analyzer_parameters:
      dt: 0.1
      start_frame: 1
      end_frame: 401
      frame_step: 1
      time_unit: seconds
      scattering:
        wavevector_q: 0.0054
      geometry:
        stator_rotor_gap: 2.0e+6

    initial_parameters:
      values: [1.0e+3, -1.5, 1.0e+2]
      parameter_names: [D0, alpha, D_offset]

    parameter_space:
      bounds:
        - {name: D0,        min: 1.0,    max: 1.0e+6}
        - {name: alpha,     min: -2.0,   max: 2.0}
        - {name: D_offset,  min: 0.0,    max: 1.0e+4}

    phi_filtering:
      enabled: false

.. note::

   In ``static_isotropic`` mode the dynamics are angle-invariant, so the fit
   uses a single isotropic diffusion law parameterised by the three
   coefficients listed above. Contrast and offset are still fitted for each
   selected angle.

Running the fit
---------------

The public entry points are lazily loaded; importing ``xpcsjax`` itself
is cheap because JAX is not pulled in until one of the seven exported
names is first accessed.

.. code-block:: python

    from pathlib import Path

    from xpcsjax import ConfigManager, fit_nlsq, load_xpcs_data

    config_path = Path("config_static_isotropic.yaml")

    data = load_xpcs_data(str(config_path))
    print(sorted(data.keys()))
    # ['c2_exp', 'phi_angles_list', 't1', 't2', 'wavevector_q_list', ...]

    result = fit_nlsq(data, str(config_path))

The :func:`~xpcsjax.optimization.nlsq.fit_nlsq` call returns a single
:class:`~xpcsjax.optimization.nlsq.results.OptimizationResult` for every mode
(for heterodyne, the per-angle detail is recorded under ``nlsq_diagnostics``;
see :doc:`heterodyne_multiangle`).

Inspecting the result
---------------------

Every field on the result object is populated by the NLSQ engine and
post-processed by the xpcsjax result builder. The most common fields
are summarised below.

.. code-block:: python

    print(result.success)             # bool, from .convergence_status
    print(result.message)             # short human-readable status
    print(result.parameters)          # jnp.ndarray, shape (n_params,)
    print(result.uncertainties)       # jnp.ndarray, shape (n_params,)
    print(result.covariance.shape)    # (n_params, n_params)
    print(result.reduced_chi_squared)
    print(result.iterations)
    print(result.execution_time)      # seconds
    print(result.device_info)         # JAX device used
    print(result.quality_flag)        # fit-quality label: reduced chi2 plus misfit checks
    print(result.sigma_is_default)    # True if no per-point sigma was supplied

Solver retry and route notes are in ``result.recovery_actions``. The memory-routing audit
appears in ``result.streaming_diagnostics`` and
``result.stratification_diagnostics``, and the raw upstream NLSQ
metadata in ``result.nlsq_diagnostics``.

.. important::

   When ``sigma_is_default`` is ``True`` the reported
   ``reduced_chi_squared`` is on the same arbitrary scale as the
   identity weighting. Do not interpret it as an absolute goodness-of-fit
   in that case. Check ``quality_flag``, the log and the residual maps instead:
   a fit in a wrong minimum can also have small, finite uncertainties. See
   :doc:`/user_guide/interpreting_results`.

Plotting the fit
----------------

For a quick visual check, evaluate the
:class:`~xpcsjax.core.HomodyneModel` at the best-fit parameters and
overlay it on the data at one ``phi`` slice.

.. code-block:: python

    import matplotlib.pyplot as plt
    import numpy as np

    from xpcsjax import HomodyneModel

    cm = ConfigManager(str(config_path))
    model = HomodyneModel(cm.config)

    phi = np.asarray(data["phi_angles_list"])
    c2_exp = np.asarray(data["c2_exp"])

    # result.parameters = [contrast per angle, offset per angle, physics]
    n_phi = len(phi)
    c2_pred = np.stack([
        np.asarray(model.compute_c2_single_angle(
            result.parameters[-3:],
            phi=float(p),
            contrast=float(result.parameters[i]),
            offset=float(result.parameters[n_phi + i]),
        ))
        for i, p in enumerate(phi)
    ])

    idx = 0  # first angle
    fig, ax = plt.subplots()
    ax.imshow(np.asarray(c2_pred[idx]), origin="lower")
    ax.set_title(f"Predicted c2, phi={float(phi[idx]):.2f}")
    fig.savefig("c2_fit_static_isotropic.png", dpi=150)

The full ``c2_pred`` tensor has shape ``(n_phi, n_time, n_time)``.

Next steps
----------

- :doc:`laminar_flow` — switch to a flow-aware mode with seven free
  parameters.
- :doc:`multistart_robust_fit` — combat local minima with
  :func:`~xpcsjax.optimization.nlsq.core.fit_nlsq_multistart`.
- :doc:`/advanced/architecture` — understand what
  :func:`~xpcsjax.optimization.nlsq.fit_nlsq` is doing under the hood.
