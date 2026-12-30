xpcsjax.config
==============

Configuration loading, parameter registry, parameter manager, and physics
validators.

.. currentmodule:: xpcsjax.config

ConfigManager
-------------

.. autoclass:: xpcsjax.config.ConfigManager
   :members:

   The constructor accepts ``config_file`` (path string, default
   ``"xpcsjax_config.yaml"``) and optional ``config_override`` (an
   in-memory mapping used *instead* of loading from file — a deep copy
   becomes the entire config and ``config_file`` is ignored when it is
   provided). Both YAML and JSON files are supported via auto-detection.

   Calling :func:`xpcsjax.optimization.nlsq.fit_nlsq` with a path-like argument constructs a
   ``ConfigManager`` for you. Pre-build one yourself when you need to
   override parts of the configuration in code:

   .. code-block:: python

      from xpcsjax import ConfigManager, fit_nlsq

      cfg = ConfigManager("config.yaml")
      cfg.config["optimization"]["nlsq"]["max_iterations"] = 500
      result = fit_nlsq(data, cfg)

Parameter registry and space
----------------------------

.. autoclass:: xpcsjax.config.parameter_registry.AnalysisMode

   The ``StrEnum`` single source of truth for the four analysis modes
   (``static_isotropic``, ``static_anisotropic``, ``laminar_flow``,
   ``two_component``). Returned by
   :attr:`xpcsjax.config.ConfigManager.analysis_mode`. Because it is a
   ``StrEnum``, members compare equal to their string values, so existing
   string-based mode checks keep working.



.. autoclass:: xpcsjax.config.parameter_registry.ParameterRegistry



.. autoclass:: xpcsjax.config.parameter_space.ParameterSpace



.. autoclass:: xpcsjax.config.parameter_registry.ParameterInfo



.. autoclass:: xpcsjax.config.physics_validators.PhysicsViolation



.. autoclass:: xpcsjax.config.types.HomodyneConfig



.. autoclass:: xpcsjax.config.types.BoundDict



.. autoclass:: xpcsjax.config.types.ExperimentalDataConfig



.. autoclass:: xpcsjax.config.types.InitialParametersConfig



.. autoclass:: xpcsjax.config.types.OptimizationConfig



.. autoclass:: xpcsjax.config.types.ParameterSpaceConfig



.. autoclass:: xpcsjax.config.types.StreamingConfig



.. autoclass:: xpcsjax.config.types.StratificationConfig



.. autoclass:: xpcsjax.config.types.SequentialConfig



.. autoclass:: xpcsjax.config.types.NLSQValidationConfig



.. autoclass:: xpcsjax.config.parameter_manager.ParameterManager



Instrument settings
-------------------

``dt``, the frame range, ``wavevector_q`` and (``laminar_flow`` only) the gap
come from the configuration and have no defaults. A missing, invalid or
misplaced key raises :class:`~xpcsjax.config.InstrumentSettingsError`, which
lists every problem found.

.. autofunction:: xpcsjax.config.require_instrument_settings

.. autofunction:: xpcsjax.config.instrument_problems

.. autoclass:: xpcsjax.config.InstrumentSettings
   :members: n_frames

.. autoexception:: xpcsjax.config.InstrumentSettingsError

Physics validators
------------------

The :mod:`xpcsjax.config.physics_validators` module enforces cross-parameter
constraints (e.g. positivity, bound consistency, mode-specific subset
requirements). The most-called entry points:

.. autofunction:: xpcsjax.config.physics_validators.validate_all_parameters
   :noindex:

.. autofunction:: xpcsjax.config.physics_validators.validate_cross_parameter_constraints
   :noindex:

These do not run during ``ConfigManager.load_config``. They return a list of
violations; ``ParameterManager.validate_physical_constraints`` wraps them.

Heterodyne-specific configuration
---------------------------------

The heterodyne path uses a parallel parameter manager rooted at
:mod:`xpcsjax.config.heterodyne_parameter_manager`. It provides the 14
physics parameters and 2 scaling parameters specific to the two-component
model. Consult the module source for the registry layout.
