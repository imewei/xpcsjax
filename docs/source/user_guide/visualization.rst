Visualization
=============

After fitting with :func:`~xpcsjax.optimization.nlsq.fit_nlsq`, generate
diagnostic plots and serialize fitted artifacts with
:func:`~xpcsjax.viz.nlsq_plots.generate_nlsq_plots`.

Quick start
-----------

.. code-block:: python

   import xpcsjax

   if __name__ == "__main__":  # the parallel renderer spawns worker processes
       model  = xpcsjax.HomodyneModel(config_dict)
       data   = xpcsjax.load_xpcs_data(config_dict=config_dict)
       result = xpcsjax.fit_nlsq(data, xpcsjax.ConfigManager(config_override=config_dict))

       xpcsjax.generate_nlsq_plots(
           model=model,
           result=result,
           data=data,
           config=config_dict,
           output_dir="results/run_001/",
       )

Output structure
----------------

For each phi angle:

- ``c2_heatmaps_phi_<idx>_<deg>deg.png`` — 3-panel comparison
  (Experimental | Fitted | Residuals)
- ``residuals_phi_<idx>_<deg>deg.png`` — 4-panel residual diagnostic
  (Residual Map | Distribution + Normal overlay | Diagonal trace |
  Residuals vs Fitted scatter)
  For ``two_component`` runs the frame-0 row and column are blanked (NaN) in
  the residual panels and in the saved ``residuals`` array, because every fit
  path drops all ``(t1, t2)`` pairs touching frame 0.
- ``simulated_data/simulated_c2_fitted_phi_<idx>_<deg>deg.png`` — single-panel
  fitted heatmap with annotated stats

``<idx>`` is the three-digit angle index; ``<deg>`` has three decimals.

Plus, under ``simulated_data/``:

- ``c2_fitted_data.npz`` — compressed numerical arrays. Default LZMA
  compression gives ~30-50% smaller files than DEFLATE on smooth correlation
  data; ``np.load`` reads it transparently. Use ``compression="deflate"`` or
  ``compression="none"`` for faster encoding at the cost of file size.
- ``simulation_config_fitted.json`` — fit parameters, uncertainties,
  reduced chi-squared, convergence status, q value, and per-angle metadata.
  When some uncertainties are not identifiable on their own (``f0`` and ``f2``
  of ``two_component``, both free), ``fit.parameters`` also lists those names
  under ``unidentifiable_uncertainties``; ``parameters.json`` and
  ``nlsq_result.json`` set ``"uncertainty_identifiable": false`` on the
  matching entries.

NPZ schema
----------

The ``c2_fitted_data.npz`` file contains the following numerical arrays:

================================ ================================== ================
Key                              Shape                              Dtype
================================ ================================== ================
``c2_exp``                       ``(n_phi, n_t1, n_t2)``            float64
``c2_fitted``                    ``(n_phi, n_t1, n_t2)``            float64
``residuals``                    ``(n_phi, n_t1, n_t2)``            float64
``phi_angles``                   ``(n_phi,)``                       float64
``t1``, ``t2``                   ``(n_t1,)``, ``(n_t2,)``           float64
``q``                            scalar                             float64
``params``                       ``(n_physics,)``                   float64
``contrast``, ``offset``         scalar                             float64
``contrast_per_angle``           ``(n_phi,)``                       float64
``offset_per_angle``             ``(n_phi,)``                       float64
``reduced_chi_squared``          scalar                             float64
================================ ================================== ================

``params`` holds the physics parameters only; the scalar ``contrast`` and
``offset`` are across-angle means, and the per-angle arrays are the values used
for each ``c2_fitted`` row (written when available).

String metadata (parameter names, analysis mode) lives in the JSON sidecar.

Performance tuning
------------------

Two backends are wired into :func:`~xpcsjax.viz.nlsq_plots.generate_nlsq_plots`:

* **Datashader (default fast path)** — used when ``use_datashader=True``
  (default); datashader is a CORE xpcsjax dependency (not an optional extra),
  so it is always available on a normal install. Renders the 3-panel
  comparison plot via a hybrid pipeline: Datashader rasterizes the raw
  c2 arrays to an 800-1200 px image on the CPU, then matplotlib displays
  the pre-rasterized image and adds colorbars / axes / titles. This keeps
  the matplotlib path tiny no matter how large the raw grid is — making
  it the only viable backend for ≳10⁶ samples per angle (e.g. 1000×1000
  t₁×t₂ surfaces) where bare matplotlib ``imshow`` becomes prohibitive.

  Per-call speedup: 5-10× over matplotlib. Combined with parallel
  multiprocessing across angles, cumulative speedup on a many-core box is
  ~50-200× over sequential matplotlib.

* **matplotlib (publication-quality fallback)** — used when
  ``use_datashader=False``, or in a broken/incomplete environment missing
  the (core) datashader dependency. Produces the full plot family (3-panel
  comparison, 4-panel residual diagnostic, single-panel simulated heatmap)
  at full matplotlib fidelity.

The ``parallel=True`` flag (default) dispatches the per-angle render across
a ``multiprocessing.Pool`` using the ``spawn`` start method. The pool size
is the smaller of ``n_phi`` and the CPUs this process may use. Model evaluation stays in the main process
(models may not be picklable across spawn boundaries); only the rendering
parallelizes.

The Datashader backend is the primary motivation for parallelism — a
single Datashader render is already fast, but with 50+ angles you want to
fan out. The matplotlib path also honours ``parallel=True``, but the
absolute speedup is smaller because matplotlib's per-call cost is already
low and IPC overhead eats most of the gain.

Datashader, xarray, and Pillow are core dependencies, installed automatically
with::

   pip install xpcsjax

If the backend is unavailable in a broken/incomplete environment and
``use_datashader=True`` (the default), the orchestrator logs a warning and
silently falls back to matplotlib — no manual intervention required. Plot
families "residuals" and "simulated" always render through matplotlib
regardless of backend choice, since those layouts (histogram, scatter,
single-panel) don't benefit from Datashader's rasterization.

Low-level API
-------------

For notebook use or custom layouts, the low-level plot functions return
``matplotlib.figure.Figure`` instances (``None`` when ``save_path`` is set):

- :func:`~xpcsjax.viz.nlsq_plots.plot_nlsq_fit` — 3-panel comparison
- :func:`~xpcsjax.viz.nlsq_plots.plot_residual_map` — 4-panel residual diagnostic
- :func:`~xpcsjax.viz.nlsq_plots.plot_simulated_data` — single-panel fitted heatmap
- :func:`~xpcsjax.viz.diagnostics.compute_diagonal_overlay_stats` — diagonal-trace
  stats, returned as a ``DiagonalOverlayResult``

Pass ``save_path=None`` to keep the Figure open for further customization;
pass ``save_path=Path(...)`` to save and close.

Model support
-------------

Both :class:`~xpcsjax.core.HomodyneModel` and the heterodyne
``HeterodynePhysicsAdapter`` (:mod:`xpcsjax.core.heterodyne_model`)
are supported. For heterodyne, the orchestrator handles the per-angle
``individual``, ``averaged`` (including ``auto`` when it resolves to
``averaged``), and reconstructable ``constant`` scaling layouts — it
validates the layout upfront and reconstructs the per-angle scaling as
needed. A :class:`NotImplementedError` is raised only for a genuinely
unsupported/unreconstructable layout (e.g. a physics-only parameter vector
with no ``per_angle_mode`` / ``constant`` diagnostics to reconstruct the
scaling from), with a clear message.

The 4-layer anti-degeneracy contract for heterodyne fitting is unaffected
by this restriction — see :doc:`../theory/heterodyne_anti_degeneracy`.
