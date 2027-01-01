Robust Multi-start Fitting
==========================

.. currentmodule:: xpcsjax


Trust-region least-squares is locally quadratically convergent but
globally bound to the basin of attraction of its initial guess. For
the seven-parameter ``laminar_flow`` model and the heterodyne models,
non-convex landscapes are common enough that a single starting point
is unsafe. The
:func:`~xpcsjax.optimization.nlsq.core.fit_nlsq_multistart` wrapper draws
multiple starts via Latin Hypercube Sampling (LHS) and returns a
:class:`~xpcsjax.optimization.nlsq.multistart.MultiStartResult`
aggregating every start, with the winning run on its ``best`` field.

``fit_nlsq_multistart`` is for the homodyne modes; on ``two_component`` it
currently raises ``ValueError``. For ``two_component``, set
``optimization.nlsq.multi_start.enable: true`` and call
:func:`~xpcsjax.optimization.nlsq.fit_nlsq`.

When to use multistart
----------------------

- The objective is known or suspected to be multi-modal.
- The user-supplied initial guess is uninformed (e.g. order-of-magnitude
  only).
- A previous single-start fit converged but ``result.quality_flag``
  flagged the solution as suspect.
- Heterodyne fits where the contrast/offset sub-space introduces
  near-flat directions.

If only one of the listed conditions holds, a single
:func:`~xpcsjax.optimization.nlsq.fit_nlsq` call followed by inspection of
``quality_flag`` and ``nlsq_diagnostics`` is usually sufficient. CMA-ES (see
:doc:`/advanced/cma_es_escape`) is the other global search; it must be enabled
in the configuration.

Calling fit_nlsq_multistart
---------------------------

The multistart entry point lives one level deeper than the public
:func:`~xpcsjax.optimization.nlsq.fit_nlsq` wrapper. The script below uses the
config from :doc:`laminar_flow`; first add
``multi_start: {enable: true, n_starts: 28}`` under its ``optimization.nlsq``
block. Keep the ``__main__`` guard: the parallel workers re-import the script.

.. code-block:: python

    from pathlib import Path

    from xpcsjax import ConfigManager, load_xpcs_data
    from xpcsjax.data import apply_angle_filtering_for_optimization
    from xpcsjax.optimization.nlsq import fit_nlsq_multistart

    if __name__ == "__main__":
        config_path = Path("config_laminar_flow.yaml")

        data = load_xpcs_data(str(config_path))
        cm = ConfigManager(str(config_path))
        data = apply_angle_filtering_for_optimization(data, cm)

        ms_result = fit_nlsq_multistart(data, cm)
        best = ms_result.best                         # winning SingleStartResult
        result = ms_result.to_optimization_result()   # winner as an OptimizationResult

``fit_nlsq_multistart(data, config)`` takes the same data/config pair as
:func:`~xpcsjax.optimization.nlsq.fit_nlsq`. The number of LHS samples is
**not** a call argument — it is read from the configuration
(``optimization.nlsq.multi_start.n_starts``), and multistart must be
enabled there (``optimization.nlsq.multi_start.enable: true``) or the
call raises ``ValueError``. The return value is a
:class:`~xpcsjax.optimization.nlsq.multistart.MultiStartResult`; its
``best`` field is the winning start ("best" is the lowest cost under the
configured ``loss`` among eligible starts; for ``loss: linear``, the lowest
chi-squared) and
``to_optimization_result()`` repacks that winner as an ordinary
:class:`~xpcsjax.optimization.nlsq.results.OptimizationResult`.

How the LHS sampling works
--------------------------

For each free parameter ``p_i`` with bound ``[lo_i, hi_i]``, the
sampler:

1. Builds a Latin Hypercube over the unit cube ``[0, 1]^d`` for ``d``
   active parameters and ``n_starts`` rows.
2. Maps each column ``i`` linearly to ``[lo_i, hi_i]``.

``sampling_strategy: random`` draws independent uniform samples instead. Any other
value logs a warning and also draws random samples; ``null`` means the default,
``latin_hypercube``.

Every sample is fitted, and the configured initial values are always added. Each
start is an independent fit. With ``use_screening: true`` only the samples nearest the
middle of the bounds are fitted (``screen_keep_fraction: 0.5`` keeps half). That takes
about half the time, but it does not look at the data, so it also drops samples that
would have reached the best fit. To save time, lower ``n_starts`` or narrow the
bounds instead.

.. note::

   ``fit_nlsq_multistart`` runs the starts **in parallel by default**:
   with the default config (``multi_start.n_workers: 0`` → auto =
   the smaller of the CPUs this process may use and the number of starts to
   fit) it dispatches each start to a
   spawn-context ``ProcessPoolExecutor``. It falls back to serial only
   for large datasets (> 500,000 points when ``n_workers > 1``) or when
   ``n_workers == 1``. Set ``multi_start.n_workers: 1`` to force serial
   execution and keep RAM pressure predictable.

Inspecting per-start outcomes
-----------------------------

The :class:`~xpcsjax.optimization.nlsq.multistart.MultiStartResult` keeps
every start, not just the winner. Iterate ``all_results`` to audit the
basin structure (continuing inside the ``__main__`` block above):

.. code-block:: python

    for i, r in enumerate(ms_result.all_results):
        marker = "*" if r is ms_result.best else " "
        print(
            f"{marker} start={i:2d}  "
            f"chi2_red={float(r.reduced_chi_squared): .4e}  "
            f"success={r.success}"
        )
    print(f"{ms_result.n_successful} converged, "
          f"{ms_result.n_unique_basins} distinct basins")

Each entry is a
:class:`~xpcsjax.optimization.nlsq.multistart.SingleStartResult`; the
aggregate counters (``n_successful``, ``n_unique_basins``,
``degeneracy_detected``) summarise the run.

Choosing n_starts
-----------------

Set ``optimization.nlsq.multi_start.n_starts`` in the config. A useful
default scaling is ``n_starts = 4 * d`` for ``d`` physical parameters
(per-angle scaling parameters are not counted), capped at ``32``. For the
7-parameter laminar-flow model this yields ``n_starts = 28``. For static
isotropic (3 physical parameters) ``n_starts = 12``
is usually enough.

Larger values cost compute roughly linearly but the marginal benefit
flattens beyond ``8 * d``.

Interaction with CMA-ES escape
------------------------------

CMA-ES (:class:`~xpcsjax.optimization.nlsq.cmaes_wrapper.CMAESWrapper`) is off
by default in every mode. Enable it with
``optimization.nlsq.cmaes.enable: true``. It is selected before the solve, never
triggered by a plateau, and takes priority over multistart in
:func:`~xpcsjax.optimization.nlsq.fit_nlsq`; individual starts do not run it.

See :doc:`/advanced/cma_es_escape` for the ``CMAESWrapperConfig`` knobs.

Next steps
----------

- :doc:`/advanced/cma_es_escape` — the other global search.
- :doc:`/advanced/anti_degeneracy` — what fires inside each start.
- :doc:`/advanced/memory_routing` — how multistart shares the memory
  router with single-start fits.
