Troubleshooting
===============

.. currentmodule:: xpcsjax


This page catalogues the failure modes most commonly seen in xpcsjax
analyses and explains the relevant runtime context (environment
variables, lazy import behaviour, anti-degeneracy controller) needed
to interpret each one.

``ImportError`` on ``nlsq`` or ``jax``
--------------------------------------

Symptom
~~~~~~~

.. code-block:: text

   ImportError: cannot import name 'CurveFit' from 'nlsq'
   ImportError: No module named 'jax'

Cause
~~~~~

xpcsjax declares ``nlsq>=0.8.2`` and ``jax`` as runtime dependencies.
If you installed the package outside of the project's ``uv`` lockfile,
or with a stale ``pip install`` that did not resolve the constraints,
these imports can fail.

Fix
~~~

Use the project Makefile target rather than ad-hoc installs:

.. code-block:: console

   $ make dev

which expands to ``uv pip install -e ".[dev]"``. This resolves from
``pyproject.toml``; use ``uv sync --extra dev`` for the locked versions.
If you are integrating xpcsjax into another project,
ensure ``nlsq>=0.8.2`` is in your environment and that ``jax`` is
installable for your platform.

Slow first compile
------------------

Symptom
~~~~~~~

The first call to :func:`xpcsjax.optimization.nlsq.fit_nlsq` or
:meth:`xpcsjax.core.HomodyneModel.compute_c2` takes much longer than subsequent
calls — sometimes tens of seconds.

Cause
~~~~~

JAX compiles the residual and forward functions via XLA on first
invocation. Compilation is amortised across all subsequent calls with
the same shapes. For ``hybrid-streaming`` strategies on very large
datasets (23M+ correlation entries), the compilation passes are
specifically why xpcsjax disables ``constant_folding`` at package load
time:

.. code-block:: text

   XLA_FLAGS=... --xla_disable_hlo_passes=constant_folding ...

Without this flag, XLA spends > 1 s in constant-folding passes per
JIT cache miss on those large closures.

Fix
~~~

* This is expected behaviour. The second call to the same function
  with the same shapes is fast.
* If first-compile latency is unacceptable in an interactive context,
  consider amortising it by warming the cache with a small synthetic
  call before processing the production data.
* Do **not** disable the XLA flags set in :mod:`xpcsjax` —
  they are tuned for the strategy router's worst-case codepaths.

NaN parameters
--------------

Symptom
~~~~~~~

After a fit, one or more entries in :attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.parameters`
is NaN. Such a result cannot be ``"converged"``: constructing one raises
``ValueError``.

Cause
~~~~~

This can happen when:

* The initial point landed in a region where the Jacobian has a NaN
  row that was not caught by the anti-degeneracy controller's first
  layer.
* The input ``c2_exp`` contains NaN entries that were not detected
  during loading.

Fix
~~~

1. Check :attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.nlsq_diagnostics` and the log for
   warnings.
2. Re-run ``xpcsjax.data.validate_xpcs_data`` against the loaded
   data dictionary to confirm there are no NaNs in ``c2_exp``.
3. Tighten the bounds. Diffusion coefficients spanning more than
   ~6 orders of magnitude in a single fit are unusual and worth
   re-examining.
4. If the failure is reproducible from a clean configuration, file an
   issue with the data shape and the YAML attached.

All-zeros or "flat" fit
-----------------------

Symptom
~~~~~~~

The fit converged, but the fitted parameters are uniformly the initial
values (or very close to them) and the residual maps show the whole signal.
Do not rely on ``quality_flag`` alone: without measured errors a flat model
can have a low reduced :math:`\chi^2`. Unweighted static and ``laminar_flow``
fits that explain nothing and have no usable covariance are labelled ``"poor"``;
``two_component`` fits are not checked for this.

Cause
~~~~~

The most common cause is bounds that pin the parameters to the
initial values — for example, a lower and upper bound that are
effectively equal, or initial values placed exactly on a bound.

Fix
~~~

* Print bounds and initial values together before the fit:

  .. code-block:: python

     names = cfg.get_active_parameters()
     bounds = {b["name"]: b for b in cfg.get_parameter_bounds()}  # also contrast/offset
     # keyed by name; fixed parameters are left out. With ``values: null`` these
     # are bound midpoints, not the start a homodyne fit uses.
     init = cfg.get_initial_parameters()
     for n in names:
         b, x0 = bounds[n], init.get(n)
         start = "fixed" if x0 is None else f"{x0:.3e}"
         print(f"{n:>12s} init={start}  bounds=[{b['min']:.3e}, {b['max']:.3e}]")

* Widen the bounds on the offending parameters.
* If the bounds genuinely should be tight, force a multistart with
  ``optimization.nlsq.multi_start.enable: true`` and ``n_starts: 8``
  (an enabled CMA-ES search takes precedence). If even multistart
  cannot move the parameters, the data is not sensitive to them — a
  scientifically interesting result on its own.

``quality_flag`` is ``"poor"`` or ``"marginal"`` but reduced :math:`\chi^2` is low
---------------------------------------------------------------------------------

Symptom
~~~~~~~

A static or ``laminar_flow`` fit logs one of these warnings:

.. code-block:: text

   The fit explains none of the variation in the data [...]
   The fit lost its diffusion term: D0*t^alpha + D_offset is at or below zero
   at every frame [...]
   A structured misfit remains: the residual is far larger than its own
   point-to-point scatter. [...]

Cause
~~~~~

The first two fits are ``"poor"``: the solver stopped where the model, or its
diffusion term, no longer depends on the parameters. If ``recovery_actions``
holds a ``*_rescue*`` tag, a retry ran and did not cure it. The third is
``"marginal"``: either the solver stopped in a wrong minimum, or the model
does not describe the data.

Fix
~~~

1. Look at the residual maps.
2. Fit again from other starting values in ``initial_parameters.values``, or
   enable multistart (``optimization.nlsq.multi_start.enable: true``).
3. If the diffusion term is lost every time, the data may show no diffusion.
   ``D0``, ``alpha`` and ``D_offset`` are then not measured.
4. If a structured misfit stays, check the analysis mode and, when contrast
   differs between angles, ``per_angle_mode``.

The exact rules are in :doc:`/user_guide/interpreting_results`.

``fixed_parameters`` / ``active_parameters`` rejected with ``ValueError``
---------------------------------------------------------------------------

Symptom
~~~~~~~

.. code-block:: text

   ValueError: fixed_parameters names unrecognized parameter(s) ['D0_typoo']
   -- not in this mode's physical parameters [...] nor a recognized
   scaling name. Check for a typo.

   ValueError: active_parameters names unrecognized parameter(s) [...]
   -- not in this mode's physical parameters [...]. Check for a typo.

   # two_component words the two typo errors differently:
   ValueError: initial_parameters.fixed_parameters: unknown parameter
   'D0_typoo'. Valid names: [...]
   ValueError: initial_parameters.active_parameters: unknown parameter(s)
   [...]. Valid names: [...]

   ValueError: fixed_parameters names scaling parameter(s) ['contrast'],
   which is not supported for this analysis mode -- fixed_parameters
   only constrains physical parameters here.

   ValueError: fixed_parameters/active_parameters/equal min and max
   bounds leave nothing left to optimize: every physical parameter in
   [...] is fixed or excluded. Free at least one parameter.

   ValueError: 'alpha' has equal min/max bounds (-1), which fix it, but
   fixed_parameters gives -1.1. Make them agree.

   ValueError: fixed_parameters/active_parameters/equal min and max bounds
   leave nothing left to optimize: every physics parameter is fixed or
   excluded, and per_angle_mode 'constant' also holds contrast and offset. [...]

Cause
~~~~~

``initial_parameters.fixed_parameters`` and
``initial_parameters.active_parameters`` (see
:ref:`fixed_active_parameters`) are validated at fit time, not at
config-load time. Each message above corresponds to a distinct mistake:

* A name in ``fixed_parameters`` or ``active_parameters`` does not match
  any physical parameter for the configured mode — almost always a typo.
  Before this validation was added, a typo'd ``active_parameters`` entry
  silently narrowed (or emptied) the intended free set instead of raising,
  which produced a confusing "all-zeros"/flat fit (see above) with no
  error at all.
* ``fixed_parameters`` names a scaling parameter in ``laminar_flow`` or a
  static mode — the key is physical-parameter-only there by design.
* ``fixed_parameters``, ``active_parameters`` and equal bounds combine to
  leave zero free physical parameters. In ``two_component`` this is an error
  only with ``per_angle_mode: constant``; the other modes still fit the
  scaling.
* A parameter with equal ``min`` and ``max`` is given a different value in
  ``fixed_parameters``.

Fix
~~~

1. Check the spelling against the physical parameter names in
   ``parameter_space.bounds`` of the mode template.
2. In ``laminar_flow`` and static modes, hold contrast or offset by giving
   it equal ``min`` and ``max`` in ``parameter_space.bounds``.
3. Free at least one physical parameter.
4. Make the ``fixed_parameters`` value equal to the bounds, or widen the
   bounds.

``convergence_status == "max_iter"``
------------------------------------

Symptom
~~~~~~~

The fit ran but did not satisfy the tolerance within the iteration
budget. ``quality_flag`` is typically ``"marginal"`` or ``"poor"``.

Cause
~~~~~

* The initial point was far from the solution.
* The bounds are too tight, forcing the trust-region solver to take
  many small steps.
* The model family is mis-specified; the solver is wandering across a
  flat or saddle-like region.

Fix
~~~

1. Raise the evaluation budget: ``optimization.nlsq.max_iterations`` in
   ``laminar_flow`` and static modes (the out-of-core route reads
   ``optimization.max_iterations``), ``optimization.nlsq.max_nfev`` in
   ``two_component``.
2. Compare ``chi_squared`` before and after raising the budget. If it
   falls, the run was truncated; if not, more iterations will not help.
3. Enable multistart. The LHS resampler is the most effective tool
   against initial-condition sensitivity.
4. If multistart fails, enable CMA-ES
   (``optimization.nlsq.cmaes.enable: true``). It is decided before the
   solve; a failed fit never triggers it.

``convergence_status == "failed"``
----------------------------------

Symptom
~~~~~~~

The trust-region solver reported a hard failure: NaN or Inf in the
Jacobian, an unrecoverable step rejection, or numerical breakdown.

Cause
~~~~~

This is rare and usually indicates a configuration or data error
upstream of the solver. The anti-degeneracy controller typically
catches the issue before the solver throws, but extreme cases fall
through.

Fix
~~~

1. Read :attr:`xpcsjax.optimization.nlsq.results.OptimizationResult.recovery_actions` and the log.
2. Validate the input data:

   .. code-block:: python

      from xpcsjax.data import validate_xpcs_data
      report = validate_xpcs_data(data)
      print(report)

3. Reduce the parameter dimensionality temporarily. Drop to
   ``static_isotropic`` and confirm that fit succeeds; then move up
   to the intended mode.

Lazy import surprises
---------------------

Symptom
~~~~~~~

A static type-checker, or an editor's "Go to definition" feature,
cannot resolve ``xpcsjax.fit_nlsq`` even though the call works at
runtime.

Cause
~~~~~

The public symbols are resolved through a module-level ``__getattr__``
to keep import-time cheap. Some tooling does not honour PEP 562 lazy
attribute resolution.

Fix
~~~

* Import the symbol from its concrete submodule for tooling-friendly
  type resolution:

  .. code-block:: python

     from xpcsjax.optimization.nlsq import fit_nlsq
     from xpcsjax.data import load_xpcs_data
     from xpcsjax.config import ConfigManager

* The literal ``__all__`` in ``xpcsjax/__init__.py`` lists every
  public symbol, so Sphinx autosummary and Pyright's
  ``reportUnsupportedDunderAll`` check both work without
  modification.

JAX environment surprises
-------------------------

Symptom
~~~~~~~

Calculations silently produce ``float32`` results, or GPU-related
warnings appear at import time, or the XLA flag string in your
environment differs from what xpcsjax sets.

Cause
~~~~~

xpcsjax sets several environment variables at package import time, but
only with ``os.environ.setdefault`` (or merging) — never with
unconditional overwrite. If your shell or wrapper script already
exported a conflicting value, xpcsjax does not overwrite it.

The package-level settings are:

* ``JAX_ENABLE_X64=1`` — mandatory; parameters span 6+ orders of
  magnitude.
* ``XLA_FLAGS`` — adds ``--xla_disable_hlo_passes=constant_folding``,
  ``--xla_cpu_multi_thread_eigen=true`` and
  ``--xla_force_host_platform_device_count=<N>`` to any existing value.
  ``N`` is concurrency-aware: ``4`` for a lone process, ``1`` when more
  than one fit runs concurrently (detected via ``XPCSJAX_FIT_CONCURRENCY``
  / ``PYTEST_XDIST_WORKER_COUNT``).
* ``NLSQ_SKIP_GPU_CHECK=1`` — v0.1 is CPU-only.
* ``JAX_PLATFORMS=cpu``, ``XLA_PYTHON_CLIENT_PREALLOCATE=false``,
  ``XLA_PYTHON_CLIENT_ALLOCATOR=platform``.

Fix
~~~

* Confirm the live values inside Python:

  .. code-block:: python

     import os, xpcsjax
     for k in ("JAX_ENABLE_X64", "XLA_FLAGS", "NLSQ_SKIP_GPU_CHECK"):
         print(k, "=", os.environ.get(k))

* If a conflicting value was inherited from the shell, unset it
  before invoking Python:

  .. code-block:: console

     $ unset JAX_ENABLE_X64
     $ python my_fit_script.py

* Never import ``jax`` (directly or indirectly) before importing
  ``xpcsjax``. The environment must be set before the first JAX
  import or the float64 promotion will not take effect.

Enabling verbose logging
------------------------

xpcsjax uses standard ``logging``. To see the strategy router, the
anti-degeneracy controller, and the NLSQ adapter at maximum verbosity,
configure the root logger, then set the level of the ``xpcsjax`` logger, which
the first import resets to ``INFO``:

.. code-block:: python

   import logging
   logging.basicConfig(
       level=logging.DEBUG,
       format="%(asctime)s %(name)s %(levelname)s %(message)s",
   )

   from xpcsjax import fit_nlsq, load_xpcs_data
   logging.getLogger("xpcsjax").setLevel(logging.DEBUG)

   data = load_xpcs_data("config.yaml")
   result = fit_nlsq(data, "config.yaml")

For lower-noise diagnostics, set ``INFO`` instead of ``DEBUG``. The
JAX backend loggers are silenced at ``ERROR`` level by xpcsjax's
``__init__.py`` so they do not flood your console with GPU-fallback
warnings on CPU-only systems.

If a fit problem persists after the steps above, capture the result
object (parameters, ``recovery_actions``, all three diagnostic
dictionaries) and the YAML configuration and open an issue.
