Laminar Flow Fit (7 Parameters)
===============================

.. currentmodule:: xpcsjax


The ``laminar_flow`` analysis mode extends the static homodyne model
with a shear term, producing seven free parameters: three diffusion
coefficients (``D0``, ``alpha``, ``D_offset``) and four shear
coefficients (``gamma_dot_t0``, ``beta``, ``gamma_dot_t_offset``,
``phi0``). The added shear modes are weakly identified from the
correlation function alone, which is why the
:doc:`anti-degeneracy controller </advanced/anti_degeneracy>` is
critical in this mode.

Configuration
-------------

A representative seven-parameter config:

.. code-block:: yaml

    # config_laminar_flow.yaml
    analysis_mode: laminar_flow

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
      values: [1.0e+3, -1.5, 1.0e+2, 1.0e-3, 0.0, 0.0, 0.0]
      parameter_names:
        [D0, alpha, D_offset, gamma_dot_t0, beta, gamma_dot_t_offset, phi0]

    parameter_space:
      bounds:
        - {name: D0,                  min: 1.0,    max: 1.0e+6}
        - {name: alpha,               min: -2.0,   max: 2.0}
        - {name: D_offset,            min: 0.0,    max: 1.0e+4}
        - {name: gamma_dot_t0,        min: 0.0,    max: 1.0}
        - {name: beta,                min: -2.0,   max: 2.0}
        - {name: gamma_dot_t_offset,  min: 0.0,    max: 1.0}
        - {name: phi0,                min: -90.0,  max: 90.0}

    phi_filtering:
      enabled: true
      target_ranges:
        - {min_angle: -10.0, max_angle: 10.0}
        - {min_angle: 170.0, max_angle: 190.0}

    optimization:
      nlsq:
        anti_degeneracy:
          enable: true
          per_angle_mode: auto
          hierarchical:
            enable: true          # optional here
          shear_weighting:
            enable: true

.. note::

   ``phi_filtering`` keeps only the angles where the shear modulation
   is large enough to constrain the four shear parameters. If no angle
   falls in a target range, xpcsjax fits the full angular range.

Running the fit
---------------

The call pattern is identical to the static case — the engine inspects
the YAML to decide which parameters are active.

.. code-block:: python

    from pathlib import Path

    from xpcsjax import ConfigManager, fit_nlsq, load_xpcs_data
    from xpcsjax.data import apply_angle_filtering_for_optimization

    config_path = Path("config_laminar_flow.yaml")

    data = load_xpcs_data(str(config_path))
    cm = ConfigManager(str(config_path))
    cm.load_config()
    # The CLI applies phi_filtering itself; in Python, apply it explicitly.
    data = apply_angle_filtering_for_optimization(data, cm)

    print(cm.get_active_parameters())
    # ['D0', 'alpha', 'D_offset', 'gamma_dot_t0', 'beta',
    #  'gamma_dot_t_offset', 'phi0']

    result = fit_nlsq(data, cm)

Reading the shear parameters
----------------------------

``result.parameters`` holds the per-angle contrast and offset first and the
physical parameters last:

.. code-block:: python

    names = cm.get_active_parameters()
    n = len(names)
    for name, value, sigma in zip(
        names, result.parameters[-n:], result.uncertainties[-n:], strict=True
    ):
        print(f"{name:>22}: {float(value): .6e} ± {float(sigma): .2e}")

A representative output (illustrative, not from any real dataset):

.. code-block:: text

                       D0:  1.124e+03 ± 8.41e+00
                    alpha: -1.487e+00 ± 4.10e-03
                 D_offset:  9.812e+01 ± 1.20e+00
             gamma_dot_t0:  4.230e-03 ± 6.10e-05
                     beta:  1.020e+00 ± 3.30e-02
       gamma_dot_t_offset:  0.000e+00 ± 1.80e-04
                     phi0:  1.234e+01 ± 9.50e-02

The relatively large uncertainty on ``gamma_dot_t_offset`` is typical:
in many datasets it is degenerate with ``gamma_dot_t0``.

What the anti-degeneracy controller is doing
--------------------------------------------

Which layers of the controller (:doc:`/advanced/anti_degeneracy`) run depends
on the execution path. A small in-memory fit like this one runs no L2, L3 or L5
(shear weighting also needs more than three angles). The two layers most
specific to this mode are:

- :class:`~xpcsjax.optimization.nlsq.per_angle_mode.PerAngleScalingPlan`
  (Layer 1) collapses the per-angle scaling space onto a small, shared set
  of parameters (``constant`` / ``averaged`` / ``individual``, resolved
  from ``per_angle_mode`` by
  :func:`~xpcsjax.optimization.nlsq.per_angle_mode.resolve_per_angle_mode`),
  so weakly constrained per-angle directions no longer inflate the
  condition number of the trust-region solve.
- :class:`~xpcsjax.optimization.nlsq.shear_weighting.ShearSensitivityWeighting`
  applies a per-angle weight ``w_min + (1 - w_min) * |cos(phi0 - phi)|^alpha``
  (single-angle ``|cos(phi0 - phi)|``, no double-angle term) so that
  low-sensitivity (flow-perpendicular) angles contribute less to the
  Jacobian.

Audit trail
~~~~~~~~~~~

Anti-degeneracy activity is reported in ``result.nlsq_diagnostics``;
``result.recovery_actions`` lists solver retries and route notes.

.. code-block:: python

    diag = result.nlsq_diagnostics or {}
    for key in ("hierarchical_active", "regularization_active", "shear_weighting"):
        print(key, diag.get(key))
    print(result.recovery_actions)

Next steps
----------

- :doc:`heterodyne_multiangle` — switch to the two-component
  heterodyne model.
- :doc:`/advanced/anti_degeneracy` — detailed description of each
  layer of the controller.
- :doc:`/theory/anti_degeneracy` — derivation and motivation.
