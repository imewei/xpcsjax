xpcsjax.service
===============

The headless **core-service layer**: the argparse-free, Qt-free orchestration
seam shared by the :doc:`command-line interface </user_guide/cli>` and the
:doc:`GUI workbench </user_guide/gui>` worker. Each function here is the pure
core of a CLI sub-command, callable without parsing arguments or touching Qt.

.. currentmodule:: xpcsjax.service

Import discipline
-----------------

The modules split along the GUI's JAX-free boundary (see
:doc:`/user_guide/gui`):

* **JAX-free** — importable in the GUI process itself: :mod:`~xpcsjax.service.events`
  (the streamed fit-progress schema), :mod:`~xpcsjax.service.config`
  (config loading + validation + templates), :mod:`~xpcsjax.service.persist`
  (result writers) and :mod:`~xpcsjax.service.noise_scale` (NumPy only).
* **Worker-side** — :mod:`~xpcsjax.service.data` and
  :mod:`~xpcsjax.service.fit` import JAX on import.
  :mod:`~xpcsjax.service.plots` and :mod:`~xpcsjax.service.fit_quality` import
  without JAX but load the plotting stack (and through it JAX) lazily when
  called, so call them only inside the spawn worker or the CLI process.

Config service (JAX-free)
-------------------------

.. automodule:: xpcsjax.service.config
   :members:

Events (JAX-free)
-----------------

The structured progress events a worker streams back to the GUI. Dependency-light
by design — standard library only — so the GUI process can import the schema
without pulling JAX in.

.. automodule:: xpcsjax.service.events
   :members:

Data service (worker-side)
--------------------------

.. automodule:: xpcsjax.service.data
   :members:

Fit service (worker-side)
-------------------------

.. automodule:: xpcsjax.service.fit
   :members:

Plot service (worker-side)
--------------------------

.. automodule:: xpcsjax.service.plots
   :members:

Fit-quality metric (worker-side)
--------------------------------

.. automodule:: xpcsjax.service.fit_quality
   :members:

Far-lag noise scale (JAX-free)
------------------------------

See :doc:`/user_guide/interpreting_results` for the block this module builds.

.. automodule:: xpcsjax.service.noise_scale
   :members:

Result persistence
------------------

.. automodule:: xpcsjax.service.persist
   :members:
