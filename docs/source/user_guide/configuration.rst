Configuration
=============

.. currentmodule:: xpcsjax


xpcsjax is configuration-driven. Almost every adjustable knob — analysis
mode, parameter bounds, initial values, optimisation strategy, output
options — is set in a single YAML file. The runtime entry point is
:class:`xpcsjax.config.ConfigManager`, which loads, validates, and exposes the
configuration to the rest of the pipeline.

The YAML schema
---------------

A minimal homodyne configuration, following the shape of the shipped
``xpcsjax/config/templates/xpcsjax_static_isotropic.yaml`` template:

.. code-block:: yaml

   analysis_mode: static_isotropic

   experimental_data:
     data_folder_path: "./data/"
     data_file_name: "experiment.h5"
     phi_angles_path: "./data/"

   analyzer_parameters:
     dt: 0.05
     start_frame: 1
     end_frame: 1000
     scattering:
       wavevector_q: 0.01
     geometry:
       stator_rotor_gap: 1.0e-3

   initial_parameters:
     parameter_names: [D0, alpha, D_offset]
     values: [1.0e3, 0.0, 0.0]    # mode-dependent length

   parameter_space:
     bounds:
       - {name: D0, min: 1.0e1, max: 1.0e5}
       - {name: alpha, min: -1.0, max: 1.0}
       - {name: D_offset, min: -1.0e3, max: 1.0e3}

   optimization:
     nlsq:
       max_iterations: 1000
       tolerance: 1.0e-8

The same top-level keys appear in heterodyne configurations
(``xpcsjax_two_component.yaml``), with two differences: ``analysis_mode``
is ``two_component`` or ``heterodyne``, and the parameter lists under
``initial_parameters`` / ``parameter_space.bounds`` cover the fourteen
heterodyne physics parameters plus the two contrast/offset scaling
parameters. See :doc:`/user_guide/analysis_modes` for the parameter
inventory of each mode.

Top-level keys
~~~~~~~~~~~~~~

``analysis_mode``
    String selecting the physics model. One of ``"static_anisotropic"``,
    ``"static_isotropic"``, ``"laminar_flow"``, ``"two_component"``
    (or its synonym ``"heterodyne"``). Drives all dispatch in
    :func:`xpcsjax.optimization.nlsq.fit_nlsq` and decides which parameter
    registry is used.

``experimental_data``
    Beamline-shaped block describing the source HDF5 file and any
    dataset path overrides. Consumed by the data loader; see
    :doc:`/user_guide/data_loading`.

``analyzer_parameters``
    Physical constants and analysis-window settings, as flat fields —
    ``dt``, ``start_frame``, ``end_frame``, ``frame_step``, ``time_unit``
    — not nested under a ``temporal`` sub-block.
    ``scattering.wavevector_q`` is the canonical :math:`q` used
    when the data does not carry per-angle q values. ``geometry``
    holds setup-specific quantities such as the stator–rotor gap for
    laminar-flow analyses.

``initial_parameters``
    ``parameter_names`` and ``values``: the optimiser's starting points, one
    number per name. ``values: null`` takes the built-in starting values, and
    ``values`` without ``parameter_names`` are ignored.

``parameter_space``
    Its ``bounds`` list gives one entry per parameter, each an object
    with ``name``, ``min``, ``max`` (see
    :ref:`parameter_space_bounds` below). There is no separate flat
    ``parameter_bounds`` mapping — ``parameter_space.bounds`` is the
    only bounds format the config manager reads. Bounds are enforced
    inside the trust-region solve via the xpcsjax parameter-transform
    layer (see :doc:`/user_guide/nlsq_fitting`).

``optimization.nlsq``
    Optimiser-specific knobs: iteration cap, convergence tolerances,
    strategy hints, anti-degeneracy controller settings, multistart
    configuration. Sensible defaults apply when fields are omitted.

Beyond these sections, additional top-level blocks — ``metadata``,
``analysis_settings``, ``phi_filtering``, ``noise_estimation``,
``performance``, ``logging``, ``quality_control``, ``plotting``,
``output``, ``validation``, ``data_filtering``, ``preprocessing``,
``v2_features``, ``memory``, ``q_tolerance_fraction`` — are recognised and merged in by
:class:`xpcsjax.config.ConfigManager`. The schema is checked at load
time; unknown top-level keys are not rejected but are logged as a
warning (possible typo).

The :class:`xpcsjax.config.ConfigManager` class
--------------------------------

The high-level entry point is:

.. code-block:: python

   from xpcsjax import ConfigManager

   cfg = ConfigManager("xpcs_config.yaml")
   cfg.load_config()
   loaded = cfg.get_config()
   print(loaded["analysis_mode"])

Constructor
~~~~~~~~~~~

.. code-block:: python

   ConfigManager(
       config_file: str = "xpcsjax_config.yaml",
       config_override: dict | None = None,
   )

``config_file``
    Path to the YAML or JSON configuration file.

``config_override``
    Optional dictionary merged into the loaded configuration after the
    file is read. Used for programmatic overrides — for example, to
    sweep an initial value or a bound without editing the YAML on
    disk.

Public methods
~~~~~~~~~~~~~~

:meth:`xpcsjax.config.ConfigManager.load_config`
    Reads the file (and applies the override), validates the result,
    and stores it on the ``config`` attribute. Returns ``None`` — use
    ``get_config`` (or the ``config`` attribute) to retrieve the dict.

:meth:`xpcsjax.config.ConfigManager.get_config`
    Returns the loaded configuration ``dict``. Equivalent to reading
    the ``config`` attribute, but explicit at call sites.

:meth:`xpcsjax.config.ConfigManager.get_model`
    Constructs and returns the physics model instance for this config's
    analysis mode — a ``CombinedModel`` for the homodyne modes
    (``static_anisotropic`` / ``static_isotropic`` / ``laminar_flow``) or a
    ``HeterodyneModel`` for ``two_component`` / ``heterodyne`` — a thin
    wrapper over :func:`xpcsjax.core.models.make_model`. To read the
    mode string itself, use the ``analysis_mode`` property.

:meth:`xpcsjax.config.ConfigManager.get_target_angle_ranges`
    Returns the ``optimization.angle_filtering`` configuration block as a
    ``dict``, or ``{"enabled": False}`` when no config is loaded, the block
    is absent, or it is not a mapping. It never returns ``None``.

:meth:`xpcsjax.config.ConfigManager.get_parameter_bounds`
    Returns a ``list[dict]``, one entry per active parameter, each with
    ``'name'``, ``'min'``, ``'max'``, and ``'type'`` keys — not a
    ``(lower, upper)`` array pair.

:meth:`xpcsjax.config.ConfigManager.get_active_parameters`
    Returns the ordered list of parameter names for the active analysis
    mode, drawn from the parameter registry. The length of this list
    is the dimension of the optimisation problem.

:meth:`xpcsjax.config.ConfigManager.get_initial_parameters`
    Returns the initial-value vector aligned with
    :meth:`xpcsjax.config.ConfigManager.get_active_parameters`.

Direct attribute access
~~~~~~~~~~~~~~~~~~~~~~~

After :meth:`xpcsjax.config.ConfigManager.load_config` has been called the entire configuration is
available as ``ConfigManager.config``. Treat this as read-only; if
you need to mutate values, construct a new manager with
``config_override``.

Programmatic overrides
----------------------

The ``config_override`` argument is a shallow-merged ``dict`` applied
on top of the on-disk YAML. It is the supported way to script
parameter sweeps:

.. code-block:: python

   from xpcsjax import ConfigManager

   for q in [0.005, 0.01, 0.02, 0.04]:
       override = {
           "analyzer_parameters": {"scattering": {"wavevector_q": q}}
       }
       cfg = ConfigManager("base_config.yaml", config_override=override)
       cfg.load_config()
       # ... pass cfg straight through to fit_nlsq ...

Override merging is performed key by key down the tree. To replace an
entire sub-block (rather than merging into it), set the sub-block to
``None`` in the override and then re-populate it.

.. _parameter_space_bounds:

Overriding bounds (``parameter_space.bounds``)
----------------------------------------------

Both modes accept a ``parameter_space.bounds`` block — the list format shown
in every shipped template. Each entry names a single parameter and supplies
an explicit ``[min, max]`` window (plus optional ``value`` and ``vary``
overrides); a partial list overrides just those parameters and leaves the
rest at their registry defaults:

.. code-block:: yaml

   parameter_space:
     bounds:
       - {name: v_beta, min: -2.0, max: 2.0}        # widen past the default
       - {name: D0_ref, min: 0.0,  max: 1.0e6}
       - {name: phi0_het, min: -10.0, max: 10.0, vary: true}

This is the supported way to **opt a parameter out of its conservative
registry default**. The heterodyne velocity exponent ``v_beta`` defaults to
``[0, 2]``, but decelerating-flow fits need a negative exponent — the C044
creep-flow dataset, for example, fits ``v_beta ≈ -0.43`` (finite because the
time grid starts at ``t_start = dt > 0``). Without an explicit override the
registry default would clamp that warm-start to ``≈ 0`` and collapse the
velocity fan. The registry default is intentionally *not* widened: doing so
destabilised the non-convex single-angle solve for fits that rely on it, so the
wider window is opt-in per config.

Template/alias names are translated to their canonical kernel entries before the
override is applied — heterodyne's public ``v_beta`` / ``phi0_het`` map to the
kernel-internal ``beta`` / ``phi0`` — so you write the same names that appear in
``templates/xpcsjax_two_component.yaml``. Entries naming an unknown parameter are
skipped with a warning rather than aborting the load. Heterodyne support for this
block (in ``ParameterSpace.from_config``) reaches parity with the long-standing
homodyne behaviour exposed through
:meth:`xpcsjax.config.ConfigManager.get_parameter_bounds`.

.. _fixed_active_parameters:

Freezing and limiting parameters (``fixed_parameters`` / ``active_parameters``)
---------------------------------------------------------------------------------

``initial_parameters`` accepts two keys that narrow which *physical*
parameters the optimiser actually varies. Both work identically in
homodyne and heterodyne configurations, and both are honored on **every**
NLSQ execution tier — the default in-memory fit, multistart, the CMA-ES
escape, the sequential tier, the out-of-core tier, hybrid-streaming, and
stratified-LS:

.. code-block:: yaml

   initial_parameters:
     parameter_names: [D0, alpha, D_offset]
     values: [1.0e3, 0.0, 0.0]        # one per name, or null
     active_parameters: [D0, alpha]   # optional: whitelist which vary
     fixed_parameters:                # optional: freeze at a constant
       D_offset: 10.0

``fixed_parameters``
    A ``{name: value}`` mapping. Each named parameter is held at ``value``
    for the entire solve — it never enters the optimizer's free vector, so
    it contributes no degree of freedom.

``active_parameters``
    An explicit whitelist of parameter names to vary; any physical
    parameter not listed is excluded from the free set (on top of anything
    named in ``fixed_parameters``). An explicit ``active_parameters: []``
    means "vary nothing" — it is not equivalent to omitting the key, which
    falls back to the mode's full parameter set.

Equal bounds
    A physical parameter whose ``min`` equals its ``max`` is frozen the same
    way, on every tier: it is held at that value (a different starting value
    is ignored), it is not counted and its uncertainty is zero. A
    ``fixed_parameters`` entry for it must give the same value. In
    ``two_component`` such a parameter cannot be a parent or a child in
    ``tied_parameters``.

    ``contrast`` and ``offset`` follow the same rule: equal bounds hold the value
    in every ``per_angle_mode`` (``constant`` freezes the scaling at it), the held
    scaling is not counted as a degree of freedom, and its uncertainty is zero.
    With one scaling value per angle, each slot whose bounds are equal is held and
    the others stay free. In ``laminar_flow`` and the static modes the held value
    is in ``result.parameters``; in ``two_component`` ``constant`` mode the frozen
    scaling is in ``nlsq_diagnostics["contrast_per_angle_fixed"]`` and
    ``["offset_per_angle_fixed"]``, not in ``result.parameters``. Every route holds it: in-memory,
    out-of-core, sequential, CMA-ES, multistart, hybrid streaming and the >= 1M-point
    stratified least-squares route, and so does ``NLSQAdapter.fit``. Layers 2-4
    address the full per-angle scaling head, so they are skipped on the hybrid
    streaming and stratified least-squares routes while a head slot is held.
    In ``two_component``, ``fixed_parameters: {contrast: 0.25}`` holds a scaling
    value the same way; in ``laminar_flow`` and the static modes
    ``fixed_parameters`` takes physical parameters only.

    Calling ``NLSQAdapter.fit`` or ``NLSQWrapper.fit`` directly applies the same
    rules as ``fit_nlsq_jax``, including ``fixed_parameters`` / ``active_parameters``
    and their name validation.

In ``laminar_flow`` and the static modes both keys are
**physical-parameter-only**. Both are validated at fit time:

* In those modes, naming a scaling parameter (``contrast`` / ``offset``, or a
  per-angle ``contrast_N`` / ``offset_N``) in ``fixed_parameters`` raises
  ``ValueError`` — hold scaling with equal ``min`` and ``max`` bounds instead.
  ``two_component`` accepts ``contrast`` and ``offset`` and holds the value.
* An unrecognized name in either key (a typo) raises ``ValueError`` rather
  than silently narrowing the free set to whatever names did match.
* Leaving zero free physical parameters (``fixed_parameters``,
  ``active_parameters`` and equal bounds combined) raises ``ValueError`` in
  ``laminar_flow`` and static modes — free at least one. ``two_component``
  accepts it and fits the scaling alone, except with ``per_angle_mode:
  constant``, which holds the scaling too and raises ``ValueError``.

See :doc:`/user_guide/troubleshooting` for the exact error text and how to
diagnose each case.

A frozen parameter still appears in ``result.parameters`` at its
configured value, with zero uncertainty and a zero row/column in
``result.covariance`` (all ``NaN`` when no covariance was measured) — it is
not omitted from the result. See
:doc:`/user_guide/interpreting_results` for the full parameter-ordering
contract.

For ``two_component``, these two keys compose with :ref:`tied_parameters`
below: a tied child is subject to the same non-varying treatment as an
ordinary fixed parameter, and a name listed as both a tied child and in
``active_parameters`` has the tie win (see the validation rules below).

.. _tied_parameters:

Tying two physics parameters together (``tied_parameters``)
-------------------------------------------------------------

**Scope: ``two_component`` (heterodyne) only.** Static (``static_anisotropic``
/ ``static_isotropic``) and ``laminar_flow`` (homodyne) modes do not accept
this key.

``initial_parameters.tied_parameters`` forces two of the 14 heterodyne
physics parameters to be numerically equal throughout optimization, e.g. to
force the reference and sample diffusion terms to match:

.. code-block:: yaml

   initial_parameters:
     tied_parameters:
       D0_ref: D0_sample
       alpha_ref: alpha_sample
       D_offset_ref: D_offset_sample

Each entry is ``{child: parent}``. The **child** is forced non-varying
(``vary: false``, the same lever as an ordinary fixed parameter — bounds,
``p0``, and CMA-ES normalization all shrink automatically). Unlike an
ordinary fixed parameter, the child is not pinned to a stored constant: every
residual evaluation overwrites the child's slot with the **parent's live**
value from that same evaluation, so the tied pair behaves as one free
variable with real joint-optimizer coupling — not two independently-fitted
values mirrored after the fact.

Validation, at config-load time:

* Both ``child`` and ``parent`` must name one of the 14 physics parameters
  (public template names, e.g. ``v_beta`` / ``phi0_het`` — the same aliases
  ``parameter_space.bounds`` accepts). The two scaling parameters
  (``contrast`` / ``offset``) cannot be tied.
* ``child`` cannot equal ``parent`` (self-tie).
* ``parent`` cannot itself be a tied child in the same map — chains are not
  supported. Tie ``child`` directly to the ultimate parent instead.
* ``parent`` must be varying. Tying a child to an already-fixed parameter is
  rejected — fix ``child`` directly via ``active_parameters`` instead.
* If ``child`` is also listed in an explicit ``active_parameters`` whitelist,
  the tie wins (a warning is logged, ``vary[child]`` is forced ``False``).
* If ``child``'s configured initial value or bounds differ from ``parent``'s,
  a warning is logged and ``child``'s value is synced to ``parent``'s — only
  the parent's bounds are enforced during optimization.

Result reporting mirrors the tie: ``result.parameters`` reports the child at
the same value as the parent, and its uncertainty/covariance row are copied
from the parent's (not independently computed, since they are the same free
variable). ``result.nlsq_diagnostics["tied_parameters"]`` records the
``{child: parent}`` map so downstream consumers know which entries are
derived rather than independently estimated.

``tied_parameters`` is honored on every production heterodyne joint-fit path
— in-memory (``constant`` / ``averaged`` / ``individual`` per-angle scaling
modes), hybrid-streaming, and stratified-LS (≥ 1M points). The one exception
is the in-memory engine route (``fit_two_component_via_engine``, the default
router for small in-scope-mode fits), which has no expansion mechanism for a
non-full-length physics vector: it detects any tied (or otherwise fixed)
physics parameter and raises internally, and its caller catches that to fall
back automatically to the tying-aware ``fit_nlsq_multi_phi`` path. This
fallback is transparent — no extra configuration is needed to combine
``tied_parameters`` with the default router.

How :func:`xpcsjax.optimization.nlsq.fit_nlsq` consumes the configuration
-------------------------------------------------------

:func:`xpcsjax.optimization.nlsq.fit_nlsq` accepts the configuration in two forms:

1. A path to a YAML or JSON file (``str`` or ``pathlib.Path``), which is
   coerced to a :class:`xpcsjax.config.ConfigManager`.
2. A pre-built :class:`xpcsjax.config.ConfigManager` instance.

A bare ``dict`` is **not** accepted — it is not coerced and, lacking a
``.config`` attribute, would not route by ``analysis_mode``.

Internally the function extracts ``analysis_mode`` first and dispatches
to either the homodyne or the heterodyne entry point. The selected
analysis mode determines:

* Which physics model is instantiated
  (:class:`xpcsjax.core.HomodyneModel` or the heterodyne stateful model).
* Which parameter registry is consulted for bounds and active-parameter
  ordering.
* Which diagnostics the single returned
  :class:`xpcsjax.optimization.nlsq.results.OptimizationResult` carries (every
  mode returns one ``OptimizationResult``; heterodyne adds per-angle detail under
  ``nlsq_diagnostics``).

Because the dispatch happens at fit time, you can hold one
:class:`xpcsjax.config.ConfigManager` instance and call :func:`xpcsjax.optimization.nlsq.fit_nlsq` on it
repeatedly with different ``data`` dictionaries; the manager itself
does not own any solver state.

Validation behaviour
--------------------

:meth:`xpcsjax.config.ConfigManager.load_config` validates:

* Presence of the mandatory top-level keys.
* Consistency between ``analysis_mode`` and the lengths of
  ``initial_parameters.values`` and ``parameter_space.bounds``.
* Numeric plausibility of bounds (``lower < upper``, finite values).
* Physical plausibility of analyzer parameters (e.g. positive ``dt``,
  ``start_frame < end_frame``).

Validation failures raise concrete exceptions with messages that name
the offending key path. Treat them as errors, not warnings —
proceeding past a validation failure is not supported.

What to read next
-----------------

* :doc:`/user_guide/analysis_modes` for the per-mode parameter
  inventory referenced by ``initial_parameters`` and
  ``parameter_space.bounds``.
* :doc:`/user_guide/nlsq_fitting` for the ``optimization.nlsq``
  sub-keys.
