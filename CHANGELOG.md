# Changelog

All notable changes to xpcsjax are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This file is the authoritative changelog. The Sphinx page at
`docs/source/changelog.rst` surfaces the same milestones for users browsing
the rendered documentation.

## [Unreleased]

## [0.1.11] - 2027-01-02

### Added

- **`multi_start.sampling_strategy: mixed_latin_hypercube` for `laminar_flow`.** Half of the starts
  stay spread over the bounds; the other half is drawn near `initial_parameters.values`. It helps
  when the initial values are rough and a single fit stops in a wrong minimum. The default stays
  `latin_hypercube`, with the same starts as before. The other modes raise `ValueError`. (#170)

### Changed

- **Multi-start fits every generated start: `multi_start.use_screening` is now `false` by default,**
  in all modes and templates. Screening kept the half nearest the middle of the bounds without
  looking at the data, and so dropped starts that would have reached the best fit. Multi-start runs
  can return a better fit and take longer: 2 to 3.5 times as long in tests, one fit at a time. Set
  `use_screening: true` for the old behaviour; a configuration that sets it keeps its value. (#170)
- **`two_component`: `regularization.mode` now has an effect in the joint fit.** `absolute` (flat
  name `tikhonov`), and `auto` with up to 5 angles, penalise the variance of the per-angle
  scaling, so those fits change. `relative`, `adaptive` and the shipped template give the same
  results as before. (#161)
- **A configuration file that cannot be read as a mapping raises `ValueError`.** This includes an
  empty file. It was replaced by `static_anisotropic` defaults with only a logged error, in the
  Python API and in the GUI worker. (#155)
- **`HomodyneModel.compute_c2` rejects a `contrast` or `offset` that is not a scalar.** With as many
  angles as time points, a per-angle array gave wrong values and no error. Call
  `compute_c2_single_angle` once per angle instead. (#156)
- **A static or `laminar_flow` fit that collapses onto a flat model is retried once.** The built-in
  starting offset of 0.8 could drive the transport rate below zero at every frame, where the model
  is constant and the solver stops. Such a fit now runs again from a contrast and offset estimated
  from the data, and the better result is kept (`recovery_actions` contains
  `collapsed_fit_scaling_rescue`). Fits that did not collapse are unchanged. (#165)
- **A static or `laminar_flow` fit that loses only its diffusion term is retried too.** The transport
  rate `D0*t^alpha + D_offset` could end below zero at every frame while the shear term still
  explained part of the data. Such a fit now runs again from other starting values, with at most two
  extra solves (`recovery_actions` contains `lost_diffusion_rescue`). Single fits that keep their
  diffusion term are unchanged. (#166)
- **`fit_nlsq_jax(..., use_adapter=True)` falls back to `NLSQWrapper` when the adapter's fit
  collapses.** The wrapper has the retries above, and can use weights and settings that the adapter
  ignores. If it fails or drops data chunks, the adapter's fit is returned, labelled `poor`. (#167)
- **A collapsed fit on the out-of-core, stratified least-squares and hybrid streaming routes is
  retried once,** on the same route, from a contrast and offset estimated on a small part of the
  data. The first fit is kept if the retry fails or is not better. Other fits run no extra
  solve, and neither does a hybrid streaming fit that did not converge. (#169)
- **An unweighted static or `laminar_flow` fit that leaves a structured misfit is labelled `marginal`
  instead of `good`.** A fit in a wrong minimum could be `good` with finite uncertainties. The label
  drops when the misfit is at least 5 times the residual's own point-to-point scatter and at least
  0.2 of the data's spread per angle, with a warning and `nlsq_diagnostics["structured_misfit"]`. A
  model that does not describe the data gives the same sign. Fitted values are unchanged. (#168)

### Fixed

- **`two_component` warns about an unknown `multi_start.sampling_strategy`.** A misspelled value drew
  random starts without a message; the other modes already warned. `null` now means the default,
  `latin_hypercube`, as in the other modes; it also drew random starts.
- **An unweighted static or `laminar_flow` fit that explains nothing is labelled `poor`.** It was
  `good`, because reduced chi-squared has no scale without measured errors. (#165)
- **A static or `laminar_flow` fit that lost its diffusion term is labelled `poor`,** weighted or not,
  with a warning and `nlsq_diagnostics["diffusion_term_lost"]`. It could be `good` with every
  uncertainty NaN. This includes a close fit to data that show no diffusion at all: its `D0`,
  `alpha` and `D_offset` have no meaning. (#166)
- **Static and `laminar_flow` in-memory fits accept an uncorrected `t1 = t2` diagonal.** The fit
  corrected its model but not the data, so arrays passed directly to `fit_nlsq` gave distorted
  results. Data from the loader gives the same results as before. A custom diagonal correction
  marked `_diagonal_corrected` is kept, also after an NPZ reload. (#164)
- **`vary: false` in `parameter_space.bounds` now holds the parameter in the homodyne modes.** It
  was ignored. The parameter is held at `value`, or at its entry in `initial_parameters.values`;
  with neither, the config is rejected. A `value` without `vary: false` logs a warning. (#157)
- **`anti_degeneracy.enable: false` switches layers 2 to 5 off on every route.** It was ignored for
  `two_component` and in-memory `laminar_flow` fits, and turned off only layer 2 in `laminar_flow`
  hybrid streaming. (#160)
- **`--max-iterations` and `--tolerance` reach every fit route.** `--max-iterations` had no effect
  on `two_component` and out-of-core fits, `--tolerance` none on the sequential route. (#158)
- **The GUI targets a config that is loaded after a run has ended,** unless a result is being
  viewed. Run used to repeat the previous config. (#159)
- **`ConfigManager.load_config()` accepts mode synonyms on a reload.** A config with
  `analysis_mode: heterodyne` raised `ValueError` after a second call. (#162)
- **`sigma_is_default` is `True` for `two_component` fits without `sigma` or `weights`.** It was
  always `False`. (#163)

- **`two_component` stratified fits (1M points and up) read their Layer-2 limits from the config.**
  `hierarchical.physical_max_iterations`, `per_angle_max_iterations` and `max_outer_iterations`
  were replaced by a hard-coded 30, 20 and at most 5, so a truncated fit could be reported as
  converged. Absent or `null` stage limits now mean unlimited: a stage stops on its tolerance,
  or when the loss falls by less than 1e-9 (relative) over 20 iterations.
- **The GUI could crash while showing a result.** Python's garbage collector ran on the background
  thread that loads the result file and destroyed old plot items while Qt was still using them.
  The GUI now collects garbage only on its main thread.

## [0.1.10] - 2026-12-21

### Changed

- **The configured `optimization.nlsq.loss` is now minimized on every Stage-1 route, not only
  named in the config.** Under a non-linear loss (`soft_l1`, `huber`, `cauchy`, `arctan`; the
  default is `soft_l1`) fitted values and uncertainties change, first of all for homodyne
  multi-angle fits of 1M points and up (the stratified least-squares route), and also for the
  sequential per-angle route, the stratified least-squares route of `two_component`, and the
  `two_component` fallback tiers. `loss: linear` keeps the previous fits.
  - Under a non-linear loss, candidates and keep-better gates (layer 2/3 candidates, multistart
    starts, multistart escapes against the plain fit, fallback tiers) are ranked by the
    configured-loss cost over the data rows. A non-finite or incomplete candidate is ineligible
    and ranks last. `chi_squared` stays the plain sum of squares. CMA-ES escapes
    rank by the cost too (see the next entry).
  - Direct callers of the stratified least-squares solvers that pass no `loss` now get `soft_l1`.
  - A plain-dict config's `loss` is now honoured by the stratified least-squares route (it was
    resolved to `soft_l1`, so `loss: linear` no longer matched the previous fits for dict callers).
  - An unknown loss name is rejected when a fit starts (`fit_nlsq` / `fit_nlsq_jax`), before any
    route or solver runs; the configuration itself loads without validating it. The
    `two_component` direct entries (`fit_nlsq_jax` with an `NLSQConfig`, `fit_nlsq_multi_phi`)
    reject an unknown loss name the same way, before any solve.
  - On `two_component` fits (the primary `NLSQAdapter` solve and the `NLSQWrapper` fallback
    tiers), `lm` is coerced to `trf` under a non-linear loss, because nlsq's `lm` supports only
    `linear`; `lm` with `linear` is unchanged.
  - The chunked-GLS approximation marker (`chunked_gls_approximation`) now also appears, only
    when the LARGE tier fitted in chunks, on the public result of `two_component` joint fits
    (linear loss included), also when a global escape keeps that fit. Multistart results carry the combined-fit markers
    (`chunked_gls_approximation`, `sequential_combination_approximation`) found in the selected
    start's `nlsq_diagnostics` or `recovery_actions`. A single homodyne fit lists the chunked-GLS
    note in `recovery_actions`, not in `nlsq_diagnostics`; a multistart result carries the
    selected start's marker in both (`nlsq_diagnostics` and its `recovery_actions` note), also
    when a `two_component` multistart escape adopts that start. Metadata
    only: no fitted number moves, and under `loss: linear` results change only by the marker and
    note appearing.
  - A fit whose chi-squared overflows (a robust cost can stay finite where the plain sum of
    squares does not) is ineligible: it ranks last in a multistart and the sequential per-angle
    route and the stratified least-squares routes report it as `failed`, not `converged`, and
    their layer-2 gates do not adopt such a candidate and replace such a baseline with an eligible
    one. A stratified least-squares fit whose native
    solve was rejected ranks last too, unless an accepted layer 2/3 candidate replaced it. In the
    `two_component` single-angle comparison and the multistart best-versus-default pick, a valid
    fit that carries no configured-loss cost now beats an ineligible one; the single-angle result
    is `failed` only when both fits are ineligible. With
    the `two_component` STREAMING tier requested but the streaming backend unavailable, the fit
    ran with the configured loss and is now ranked by it.
  - The solvers that cannot take `loss=` from nlsq are loss-aware too (see the next entry):
    out-of-core, hybrid streaming, the `two_component` STREAMING tier and CMA-ES. A multistart
    start that carries no configured-loss cost still ranks below every start that does, and
    when no start has one the winner is chosen by chi-squared with a warning. The keep-better
    of a `two_component` multistart escape against its warm start or default fit also compares
    chi-squared when either side carries no cost. When every start fails under a non-linear
    loss, a start that dropped chunks never displaces a complete start with a finite
    configured-loss cost (a complete start with an infinite cost, e.g. one that raised, can
    still rank behind it), and `raise_on_total_failure=True` now also raises for a failed fit at
    zero-volume bounds.
  - The robust joint keep-better floor of a heterodyne fit now also weighs the Stage 1
    fallback: under a non-linear loss a solve that is worse than the cheaper of the seed and
    the Stage 1 fallback reverts to that one. `linear` is unchanged.
  - Under a non-linear loss the sequential per-angle sub-fits stop at `xtol=1e-12` (was the
    default `1e-8`, which ended them after 2-3 steps, up to 3% above their minimum). Their
    evaluation budget, when `optimization.nlsq.max_iterations` is unset, is now 10000 (the
    templates' value; was 1000), since an ill-conditioned sub-fit can need ~1600 evaluations
    to reach it. A configured budget is used as given; an explicit `max_iterations: null` counts
    as unset. `linear` sub-fits are unchanged. A polish restart whose squared residuals overflow
    is no longer kept over a usable solve.
  - Under a non-linear loss, of two `two_component` fallback attempts in the same tier the one
    with the lower configured-loss cost is kept (a tie keeps the later one); `linear` still keeps
    the last attempt.
  - Under a non-linear loss, `two_component` fallback fits rank by the configured-loss cost across
    tiers and among retries, the STREAMING tier included (it minimizes the configured loss now);
    `linear` keeps the reduced chi-squared order.
  - Under a non-linear loss, when a `two_component` fallback tier stops on its evaluation budget,
    a strictly better poor fit from an earlier tier is returned instead (with its own status); the
    cascade still stops there. `linear` returns the budget stop as before.
  - A homodyne stratified least-squares fit whose native solve was rejected is reported `failed`,
    never `max_iter`.
  - New reference check against `scipy.optimize.least_squares(loss=...)` per route and loss
    (`tests/optimization/test_unified_loss_reference.py`), including each sequential per-angle
    sub-fit on its own problem.
  - A robust-loss covariance rejects a residual vector whose length differs from the Jacobian's
    row count with an explicit `ValueError` (mapped to the NaN placeholder by its callers). The
    blocked robust computation would otherwise have used different row sets for cost and
    curvature; the previous full-matrix product failed on the mismatch with a numpy error.
    `linear` is unchanged.

- **The configured loss now also reaches the solvers that cannot take `loss=` from nlsq:
  out-of-core, the streaming routes, streaming layer 2 and the CMA-ES search and polish.** Under
  a non-linear loss fitted values and uncertainties change on these routes (the default is
  `soft_l1`); `loss: linear` keeps the previous fits. `chi_squared` and `reduced_chi_squared`
  stay the plain sum of squares everywhere.
  - Out-of-core: each chunk's residual and Jacobian are reweighted the way nlsq does, steps are
    accepted and the fit stops on the cost, and the covariance is the reweighted Gauss-Newton one.
    Under a non-linear loss `info` carries `cost` and `loss`. Where `huber`, `cauchy` and
    `arctan` floor most rows' curvature, the damping is taken in the metric of the floored
    weights, so fits from starts 1-2% off an outlier-heavy optimum reach the cost SciPy reaches
    (within 1e-3 relative) and report converged rather than `line_search_stalled`.
    `fast_chi2_mode` (opt-in, off by default) only pre-screens trial steps on the cost of every
    10th chunk: a step is accepted on the full-data cost, a stall is declared only after the same
    search on the full-data cost has also failed, and a step the sample damped never declares
    convergence. The returned point therefore never costs more, under the configured loss, than
    the start. It is slower than before (about 15% under `linear` and 30% under `soft_l1` over
    the default on a 12-chunk fixture, where the sample is two chunks) and no longer faster than
    the default there. With the mode off the fits are unchanged.
  - Streaming (homodyne hybrid streaming and its fallback, `two_component` hybrid streaming,
    `StreamingExecutor`, the fallback chain's STREAMING tier): nlsq's optimizer minimizes the
    sum of squares of `target - func`, so the model handed to it is `y - g(y - model)` with
    `g(r)**2 == rho(r**2)`; the target stays the data. nlsq's residual weighting stays
    warm-up only. Covariances come from a chunked reweighted Gauss-Newton product on the raw
    residual, never from the optimizer's transformed Jacobian; where that is unknown the covariance
    is NaN with `covariance_is_placeholder=True`. The `two_component` STREAMING tier no longer
    warns that it ignores a robust loss.
  - Streaming layer 2 minimizes `sum(rho(w * r**2))` (laminar: `w` the shear weight; `two_component`:
    `w = 1`) plus the penalty on the cost, and its start/end guard compares costs. Under a
    non-linear loss its covariance is the data-only reweighted Gauss-Newton one (the penalty is no
    longer part of it); `linear` keeps the Hessian covariance.
  - CMA-ES: the search runs on the transformed residual. The warm start always follows `loss`.
    `refinement_loss` now defaults to unset (`None`), which makes the polish follow `loss`; an
    explicit value applies to the polish only and logs one warning per CMA-ES wrapper when it differs from
    `loss`. The three templates that set `refinement_loss: "linear"` no longer do. An unknown
    `refinement_loss` now raises `ValueError` when the configuration is parsed (it used to pass
    through). The polish-skip comparison, the warm-start/search keep-better and the multi-seed
    keep-best compare the cost, so a kept candidate can have a higher `chi_squared` than the one
    it beat. `CMAESResult` keeps its fields; the cost the comparisons rank by is in
    `diagnostics["ranking_cost"]` (set by `CMAESWrapper.fit`; `None` only when none was computed under a non-linear loss; the sum of squares under `linear`).
    `CMAESWrapper.fit` gains `warmstart_cost` and `rank_residual_fn` arguments (the latter ranks
    the polish by the data rows only, for fits whose residual carries penalty rows). Log messages
    of those comparisons say "cost" (also under `linear`).
  - New route by loss matrix (`tests/optimization/test_unified_loss_matrix.py`) for these
    routes: the configured loss reached the solve (checked on the transformed objective), the cost
    is within 1e-3 of `scipy.optimize.least_squares` with the same loss, and `soft_l1` stays within
    noise of `linear` on noise-only data. Its full matrix is a `HEAVY_NODES` node.

### Fixed

- `two_component` fits with a fixed or tied physics parameter failed to evaluate the
  fitted surface (`ValueError: Expected N varying values, got 14`), so no `c2_fitted`,
  plots or fit-quality metrics were produced.
- `optimize_per_angle_sequential` / `optimize_single_angle` called directly with a robust
  `loss` and an `f_scale` other than 1 scaled the per-angle covariance at unit scale; it now
  uses the `f_scale` the solver used. Fits through `fit_nlsq` are unchanged (`f_scale` 1).
- Direct callers of `optimize_per_angle_sequential` / `optimize_single_angle` that pass
  `f_scale=None` (scipy's default sentinel) work again under every loss; `None` means 1.0.
  Under `linear` an array `f_scale` is ignored again, as before, instead of raising TypeError.
- The APS-U reader mislabelled (q, phi) when the dynamic partition is sparse: it read each
  `processed_bins` entry as a position on the full q x phi grid. It now maps the dynamic bin
  through `xpcs/qmap/dynamic_index_mapping` and raises on an unusable mapping. Files without
  the dataset read as before (dense indexing), with a warning when there are fewer dynamic bins
  than grid cells, since a sparse file without the mapping is still mislabelled. The NPZ cache
  version is bumped to 2.2, so caches built from a sparse file are rebuilt from the HDF5. Not
  checked against a real APS-U file.
- A chunked laminar CMA-ES search (`cmaes.data_chunk_size` below the number of rows) no longer
  fails with `loss: linear` (or any other loss). The search model ignored the row indices nlsq
  hands it and returned the whole prediction vector for every block, so the first block failed
  (`model output shape (1800,) does not match ydata shape (1024,)`) and the route returned a
  failed fit with infinite chi-squared. The model now returns only the block's rows, so a
  chunked search matches the unchunked one (within 1e-6 relative). The unchunked search is
  unchanged (bit-identical under `linear`).

## [0.1.9] - 2026-12-12

### Added

- `filelock>=3.12` is a runtime dependency; without it, normal installs lost the
  out-of-core compile cache (#139).
- Homodyne per-angle artifacts record `scaling_phi_deg`, the angle of each
  `contrast_i`/`offset_i` slot; the GUI comparison matches by it.
- Fit-data NPZ/JSON add `contrast_per_angle` and `offset_per_angle`; the scalar keys
  remain as summaries (#139).
- **Far-lag noise-scale diagnostic in `fit_quality`**
  (`xpcsjax/service/noise_scale.py`, hooked into
  `xpcsjax/service/fit_quality.py`). Per angle, `nlsq_diagnostics["fit_quality"]["noise_scale"]`
  reports the scatter (`1.4826 * median(|x - median(x)|)`) of the far-lag tail of the
  data and of the fit residual `c2_exp - fitted surface` on the same cells, their
  `residual_to_data_ratio`, the `support` used (`common_finite` / `data_finite`) and,
  per series, `block_mad_ratio` and `block_median_drift_over_scatter` over five
  waiting-time bands. The support is the strict upper triangle with `i >= 1` and lag
  `>= max(1, N // 2)` (frame 0 and the diagonal band excluded). A series reports one of
  `ok` / `insufficient` (fewer than 30 finite cells) / `constant` / `degenerate` /
  `unavailable`, with reasons `shape_mismatch`, `memory_guard` (working memory above
  1 GiB, N above about 18,900), `computation_failed`, and for the residual
  `fit_failed`, `evaluation_failed`, `pairing_unverified` and `no_finite_residual`. The
  `two_component` residual is reported only when `phi_angles_list` is finite and
  strictly increasing. Advisory and read-only: it is not the fit's sigma, must not
  normalize chi-squared, and changes no weight, sigma, `quality_flag`, `nrmse` or gate.
  It runs under its own error boundary: a setup, import or assembly failure drops the
  key, a failure computing one angle's series marks that series `computation_failed`,
  and a failure of the summary log line leaves the assembled block intact; none of them
  changes the rest of `fit_quality`. See "Far-lag noise scale (advisory)" in the
  interpreting-results guide.

### Removed

- **Breaking:** `xpcsjax.cli` no longer exports `main`; use
  `from xpcsjax.cli.main import main` (#81).
- **Breaking:** unused code: `optimization.numerical_validation`,
  `optimization.batch_statistics`, `optimization.nlsq.jacobian`, `NLSQNumericalError`,
  several `jax_backend` batch/validation/performance helpers, unused parameter
  validators, and `GradientCollapseMonitor.get_response` / `compute_reset_params` and
  their two settings (`reset_per_angle_to_mean`, `lambda_multiplier_on_collapse`) (#136).
- `experimental_data.cache_directory` (never read; warns when `cache_file_path` is
  not set) and `memory_threshold_gb`
  (only logged) (#81, #138).
- **Unused code found by the Tier B review** (no fit result changes):
  `xpcsjax.data.config` (no importer in the package; the loader has its own
  `load_xpcs_config` and `XPCSConfigurationError`), `HeterodyneModel.compute_g1_reference` and
  `compute_g1_sample` (untested 1-D helpers using a pointwise form that does not match the
  fitted two-time model), `jax_backend.get_device_info`, the write-only QC `_quality_history`
  and its `save_quality_history` option, and from `data/memory_manager.py` the three unused
  exception classes, `MemoryStats.get_pressure_level`, `MemoryPressureMonitor.get_pressure_trend`
  (with its pressure-history buffer) and `AdvancedMemoryManager._optimize_garbage_collection`
  (#137).

### Fixed

- **A homodyne fit of 1M points or more whose dense solve fits in memory is solved
  in full again.** The memory decision said "standard", but a point-count split then
  sent the fit to `curve_fit_large` (`LARGE` from 1M points, `CHUNKED` from 10M). With
  the `loss` and `x_scale` xpcsjax passes, `nlsq` 0.8.2 cannot use its exact streaming
  solver and falls back to chunked GLS: it fits each chunk on its own and combines the
  chunk optima by precision, which is not equivalent to a full-batch fit for nonlinear,
  robust-loss or bounded problems. In a 1.2M-point probe it used 10 chunks and moved the
  parameters by about 1e-4 (relative) from the full-batch `trf` fit. Such fits now go
  through the standard `trf` solve. Fitted values and covariances on those fits can
  change. `performance.strategy_override: large|chunked`, a failed `STREAMING` tier and
  the heterodyne `LARGE` tier (chosen when the Jacobian does not fit in memory) still
  reach chunked GLS.
- **Chunked GLS is explicit and reported.** The four `curve_fit_large` call sites pass
  `Auto(exact=None, ...)` (`xpcsjax/optimization/nlsq/chunked_gls.py`), which keeps their
  routing and numerics and drops the `nlsq` "exact streaming not used" warning. A fit that
  took the chunked path (1M points or more) carries a `chunked_gls_approximation:`
  entry in `recovery_actions` and logs a warning (homodyne), or sets
  `metadata["chunked_gls_approximation"]` (heterodyne, no log line).
- Hybrid streaming failed with `TypeError` on `nlsq` 0.8.2, which removed the
  unused `warmup_lr_refinement` and `warmup_lr_careful` settings. They are no
  longer passed on; the config keys are still accepted and have no effect.
  The minimum is now `nlsq>=0.8.2` (#142).
- Multistart: a broken worker pool (`BrokenProcessPool`) or a `PicklingError` reruns the
  starts sequentially instead of recording every pending start as failed. `n_starts < 1`,
  or no valid starting point, raises `ValueError` (#143).
- Reduced chi-squared is NaN, and `quality_flag` is `"unknown"` instead of `"good"`, when
  chi-squared is not finite or no data degrees of freedom are left (#143).
- A YAML key with no value (`data_filtering:`, `phi_filtering:`, ...) no longer raises;
  `load_xpcs_config` raises `XPCSConfigurationError` when the top level is not a mapping
  (#143).
- `initial_parameters`: two names that resolve to the same parameter (an alias and its
  canonical name, or a repeat) raise `ValueError`; a non-string entry in
  `active_parameters` raises; unknown names are skipped with a warning (#143).
- The "at lower/upper bound" report after a fit compares against the bounds the solver
  used, not the registry defaults (#143).
- `--phi` and `--phi-angles` reject `nan` and `inf` (#143).
- `data_filtering.phi_range` with only `min` or only `max` is a plain comparison on the raw
  angles. It used to pass an infinite bound to the wrapped-window mask, which also kept
  -180 for `min: 170` and +180 for `max: -170` (#143).
- Saving the fitted-data NPZ with the default LZMA compression falls back to DEFLATE-9,
  with a warning, when the Python build has no `lzma` module (#143).
- The config generator rejects non-positive `--q`, `--dt`, `--gap`, `--start-frame` and
  `--time-length`, and any `--frame-step` other than 1, when parsing the flags (#143).
- Failing to create the output directory after a finished fit no longer aborts the run
  (#143).
- **Breaking:** the `laminar_flow` shear factor in c2 is now `[sin x / x]^2`,
  `x = q h cos(phi0 - phi) Gamma / 2` (He et al. 2024, Eq. 13; He et al. 2025, Eq. 1).
  Earlier versions, including v0.1.8, evaluated `[sin(x/pi) / (x/pi)]^4`. Fitted
  shear parameters change and earlier `laminar_flow` results should be refitted: at
  weak shear the old `gamma_dot_t0` is about `pi / sqrt(2)` (2.2) times too large;
  at stronger shear no single factor converts it. `safe_sinc` is now the normalised
  sinc, and the shear part of `g1` is `|sinc|`. Static and `two_component` results
  are unchanged. The upstream `homodyne` package still has the old form.
- Unsorted phi angles no longer pair rows with another angle's scaling, sigma or theory,
  in fits and plots (#80).
- Repeated phi angles work in `constant` and CMA-ES homodyne fits and in their plots.
- Static configs could resolve to `laminar_flow` in `HomodyneModel` (#80).
- `two_component` non-unit uniform weights under a robust loss are no longer dropped (#81).
- Large and chunked `averaged`/`constant` fits no longer fail on an `x_scale` shape
  mismatch; timed-out multistart workers are killed (#139).
- Blank (`null`) config sections and `initial_parameters.values: null` no longer crash;
  one-sided `two_component` bounds are honoured (#138, #139).
- Element-wise g1 times map to the nearest grid index; the meshgrid cache no longer
  returns another time axis's grid and is capped at 256 MiB (#139).
- Same-named data files sharing a cache folder no longer reuse each other's cache.
- `update_config` of the data folder or file name changes the file that is loaded (#139).
- Failed fits report no NRMSE or residual metrics.
- A bad `--output` is rejected before the fit; result files follow the umask; NPZ saving
  no longer fails above 1000 chunks (#138).
- CLI and install: `--threads` no longer aborts XLA, `--quiet` reaches homodyne fits, plot
  names no longer collide, config writes are atomic, shell activation and uninstall
  fixes (#80, #138).
- GUI: event ordering, project switching, killed or dead runs, figure export and integer
  C2 preview (#80, #138).
- `two_component` residual diagnostics no longer include frame 0. Every `two_component`
  fit path drops all `(t1, t2)` pairs that touch frame 0, but the plots still showed the
  model's placeholder value (0.5) there. On C045 those 800 points moved the Normal overlay
  from sigma 0.040 to 0.063 and stretched the histogram and scatter axes. Frame 0 is now
  blanked in the residual map, histogram, diagonal, scatter, 3-panel comparison, datashader
  panel, the saved `residuals` array and the GUI residual views (also for results saved
  earlier). `plot_residual_map` and `plot_nlsq_fit` take `exclude_frame0` (#145).
- **`sigma_source` names what hybrid streaming and the adapter divided by** (#110).
  Hybrid-streaming results recorded no `sigma_basis`, so, with stratification
  diagnostics off (the default), a streaming fit that divided by the 0.01 placeholder
  was labelled `none_unweighted`, and one with unit weights `data`. They now record it with the rule stratified least squares uses (the per-row
  `sigma` when an angle repeats, else the grid). The opt-in `NLSQAdapter` never divides
  by `sigma`; `NLSQAdapter.fit` now records `data_dropped` for a `sigma` that differs from
  point to point, even slightly (it was labelled `data`), and `none_unweighted` or
  `data_uniform_dropped` for a placeholder or uniform one. The quality-flag section of `interpreting_results.rst` now matches the code for
  `laminar_flow` and static fits graded by the reduced-chi-squared classifier (`< 1.5` good,
  `< 3.0` marginal; the bound count is not used) and names the routes that override it and
  the other classifiers. Fit
  results are unchanged. One rule for a uniform `sigma` across routes is not part of
  this change: it would alter fit results (and the parity goldens), so it stays a
  maintainer decision; the scale differences remain documented and labelled per route.
- **`laminar_flow` and static fits reject a `t1`/`t2` pair they cannot read** (#108).
  Gridded input whose `t1` and `t2` hold different times, or a 2-D time grid that is
  not `indexing="ij"` (`numpy.meshgrid`'s default is `"xy"`), used to fit without an
  error: the fit read `t1[:, 0]` and `t2[0, :]` and used one axis for both, so a
  shifted `t2` had no effect and an `"xy"` grid became a constant axis. `fit_nlsq_jax`,
  `NLSQWrapper.fit`, `NLSQAdapter.fit`, `fit_nlsq_multistart` and `fit_nlsq_cmaes` now
  raise `xpcsjax.optimization.exceptions.NLSQTimeAxisError` (the type the hybrid
  streaming route already raises). It is not a `ValueError`, so no adapter or wrapper
  fallback turns it into a result. Pre-stratified rows, the loader's and cache's equal
  axes, and, for `NLSQAdapter` only, one `(t1, t2)` per observation (it ravels them
  with `g2`) are unchanged; core and the wrapper read 1-D times as marginals, so rows
  without `phi_flat` are checked as a grid there. Axes equal to round-off pass.
- **A layer-2 fit on rows without `chunk_sizes` keeps its result** (#115). The
  result step cut such phi-ordered rows into sequential slices that missed an
  angle; the residual function refused them, so a finished layer-2 solve was
  thrown away (and the stratified-LS fallback failed the same way). Rows without
  `chunk_sizes` now go into the result step as one chunk, which gives the
  full-batch residuals (the residual function evaluates all rows in one pass
  whatever the chunking). The result reports it as
  `streaming_diagnostics["result_step_chunking"]`: `"stratified"` when the
  original stratification was reused, `"single_chunk"` otherwise. The
  stratified-LS solve still slices such rows sequentially.
- **The `LARGE` strategy of `NLSQWrapper` works with `enable_recovery=False`**
  (#106). It passed `full_output=True` to `curve_fit_large`, which raises on the
  chunked path and returns five values in memory, so the large tier always failed
  and the problem was solved in memory by the `standard` tier. It now takes
  `(popt, pcov)`. Chunks NLSQ leaves out of a chunked fit are reported as
  `info["dropped_chunks"]` on this path too, and by `LargeDatasetExecutor`, which
  returns `"partial"` instead of `"converged"` for them (#102). The
  `two_component` `NLSQWrapper` large tier cannot drop chunks: its residual is not
  pointwise over `xdata`, so NLSQ refuses to chunk it and the wrapper moves to the
  in-memory tier; a test pins that.
- **Equal `min`/`max` bounds on `contrast` or `offset` hold the scaling value**
  (#103), as they hold a physical parameter. The fit used to fail, or in
  `per_angle_mode: constant` ignore the bound. A held slot keeps the bound value,
  has zero uncertainty and is not counted in the degrees of freedom. This holds
  for `laminar_flow`, the static modes and `two_component`, in every per-angle
  mode, on the in-memory, adapter, out-of-core, sequential, CMA-ES and multistart
  routes (a dense scaling head holds exactly the slots whose bounds are equal).
  `NLSQAdapter.fit` holds too; the `two_component` heterodyne adapter strips
  equal-bounds slots of any parameter. Where to look: in `laminar_flow` and the
  static modes the held value is in `result.parameters`; in `two_component`
  `constant` mode the frozen scaling is in `nlsq_diagnostics["contrast_per_angle_fixed"]`
  and `["offset_per_angle_fixed"]`, not in `result.parameters`.
  The hybrid streaming route and the stratified least-squares route (>= 1M points,
  homodyne and `two_component`) hold it too (#121); they no longer raise
  `NLSQHeldScalingNotSupportedError`, which is removed. Layers 2-4 address the full
  per-angle scaling head, so they are skipped on those routes while a head slot is
  held; hybrid streaming then divides data and model by sigma, so weights still apply.
  A held slot stays an exact-zero covariance row and column even when the rest of the
  covariance is a NaN placeholder. A hold given only as `resolved_physical` metadata
  (no bounds) is honoured on a direct strategy call.
- **`NLSQAdapter.fit` and `NLSQWrapper.fit` called directly hold equal-bounds
  physical parameters** (#105) as `fit_nlsq_jax` does; an equal pair used to reach
  the solver and fail with "Lower bounds must be less than upper bounds".
  `fixed_parameters` / `active_parameters` in the config now also apply to these
  direct calls, and #100's name validation runs on them (a typo raises). Direct
  `two_component` calls: `fit_nlsq_jax` returns the full physics vector with the
  held entries at zero uncertainty; `fit_nlsq_multi_phi` with every physics parameter
  held in `constant` mode raises a `ValueError` naming the cause. In `two_component`,
  `HeterodyneParameterManager.set_bounds` with equal bounds now holds the parameter at
  that value (it kept varying), and `reseed_initial_values` no longer moves a physics
  parameter held by equal bounds
  (it logs a warning with the kept and ignored values).
- `sigma_source` now says what the route divided by, not whether the caller supplied a
  `sigma` (#110, partly). The standard route reports `data_uniform_dropped` for a uniform
  `sigma` it drops before solving; sequential, out-of-core and stratified least-squares
  and CMA-ES fits report `default_constant_0.01` (CMA-ES with shear weighting adds
  `+shear_weights`) for the placeholder they divide by; a route that divides by 1 reports
  `none_unweighted`. Sequential fits
  record `device_info["quality_flag_basis"] = "angle_success_rate"`: their rating counts
  solved angles and does not read chi-squared. The chi-squared scale differs by route, and
  the rows and fitted parameters can too (see "Which sigma each route divided by" in the
  results guide). Fit results are
  unchanged, except that a stratified least-squares fit given no `sigma` at all (unit
  weights, a direct call) now reports its real chi-squared: the result evaluator treated
  the missing `sigma` as NaN and masked every row, so it reported 0. One rule for a uniform `sigma` across routes is left to the maintainer.

### Changed

- The warning for a rank-deficient `two_component` Jacobian now names the parameters
  that are not identifiable. A one-angle fit also cannot separate `phi0` from `v0` and
  `v_offset`, because `phi0` enters only through the constant `cos(phi + phi0)`; before,
  the log said only that the covariance is unknown. Parameters outside the null space
  now keep their uncertainty instead of every sigma becoming `nan`, on the in-memory
  and the 1M-point stratified paths. The 1M-point path names the parameters only when
  at least one stays estimable (#147).
- `--threads N` replaces `OMP_NUM_THREADS` / `MKL_NUM_THREADS` inherited from the
  environment; before, an inherited value won (#143).
- `${VAR}` and a leading `~` in YAML paths of the output directory settings are expanded;
  an unset variable stays literal (#143).
- **Breaking:** `dt` and the gap come only from `analyzer_parameters`, never from the
  data or the time spacing. `compute_theoretical_fits` requires `config=`;
  `calculate_diffusion_coefficient` and `calculate_shear_rate` require `dt`. The `t=0`
  floor is `dt/2` (at least 1e-8), which moves results when the grid spacing differs from `dt` (#138).
- **Breaking:** APS-old loading keeps only rows inside the q band (no widening to the 10
  nearest). Matrix/bin count or shape mismatches, unsafe dtype narrowing and a bad
  `q_tolerance_fraction` raise. Older caches are rebuilt once (#80, #138).
- **Breaking:** abbreviated long CLI options and `--multistart-n 0` are parse errors;
  non-positive iteration, tolerance or thread values and non-finite initial values are
  rejected (#138, #139).
- **Breaking:** an unknown homodyne `regularization.mode` (including `tikhonov` and
  `adaptive`) raises `AntiDegeneracyConfigError`; `null` on `laminar_flow` streaming
  means `relative` (#139).
- **Breaking:** unknown `two_component` active/fixed names, string `vary` flags and
  NaN/inf in `fit_nlsq` data, time or angle arrays raise; `xpcsjax-config --validate`
  reports empty or non-mapping files as errors (#80).
- **Breaking:** a wrong-length numeric `x_scale` raises in `two_component` joint solves,
  which now apply it (it was dropped) (#139).
- `two_component` `fixed_parameters` holds `contrast`/`offset`; configs that listed them
  fit differently (#139).
- `--initial-*` changes only the flagged start value and is ignored, with a warning, for a
  parameter that is not fitted. A misspelled homodyne name that leaves a parameter
  without a value raises (#140).
- `regularization.enable: false` or `mode: "none"` turns Layer 3 off; `two_component`
  hybrid streaming with template settings now runs it (#81).
- Uncertainties and reduced chi-squared change: fixed parameters, diagonal rows,
  zero-weight pixels and Layer 3 penalty rows no longer count, and averaged-mode
  covariance uses the expanded degrees of freedom (#80, #81, #139).
- The opt-in `NLSQAdapter` no longer fits `t1 == t2` rows and rejects times beyond its
  fixed grid (`fit_nlsq_jax` falls back with a warning) (#81, #139).
- A solver that reports failure is no longer labelled converged (a budget stop is
  `max_iter`); out-of-memory failures are not retried or sent to a denser tier (#138).
- QC no longer replaces infinite values by default (`repair_infinite_values: false`).
- Two-sided `phi_range` windows match across ±180°; an explicit `--phi` subset overrides
  the configured phi window (#138, #139).
- An explicit `experimental_data.file_path` wins over the legacy folder/filename pair;
  `use_caching: false` is honoured; `memory_fraction` affects strategy routing (#80).
- `diagnostic_covariance` moved from the result JSON to the NPZ; saved parameter names
  follow solver order (#80).
- XLA fast-math is no longer enabled on AVX-512 hosts (#139).
- Config templates list only keys the code reads; static templates drop `execute_layers`
  and `per_angle_mode` (#136, #139).
- **Pre-stratified row input is refused by name on two routes** (#109). Hand-built
  rows (`phi_flat`, `t1_flat`, `t2_flat`, `g2_flat`) were misread without an error:
  the out-of-core route read `g2` as a `(n_phi, n_t1, n_t2)` grid in axis order (a
  chi-squared of 21991 on shuffled rows where the same data as a grid gave 1065), and
  the stratified least-squares route modelled one time axis from `t1`, so rows whose
  `t2` holds other times (an upper triangle) got the wrong model values. The
  out-of-core route now raises
  `xpcsjax.optimization.exceptions.NLSQPreStratifiedInputError` for rows (pass gridded
  data), and the stratified least-squares route raises `NLSQTimeAxisError` when `t1`
  and `t2` hold different times. Neither is a `ValueError`, so no fallback turns it
  into a result. Rows of both triangles on the stratified route, and every gridded fit,
  are unchanged, as is a gridded `g2` that carries a flat `phi_flat` cache; rows are flat
  observations with a `phi_flat` of the same length. The two time axes are compared to
  round-off, as in #108. The package never builds such rows for these routes itself.
- **BREAKING for configurations: instrument settings come from the configuration only.**
  `analyzer_parameters.dt`, `start_frame`, `end_frame`, `frame_step`, `time_unit`,
  `analyzer_parameters.scattering.wavevector_q` and (`laminar_flow` only)
  `analyzer_parameters.geometry.stator_rotor_gap` have no built-in values. Every
  template ships them as `null`; a missing, blank or invalid value is an error that
  names the key. Key moves:
  - `end_frame: -1` ("all frames") is rejected; give the last frame. An `end_frame`
    beyond the data file is an error, no longer clamped. `frame_step` must be 1 and
    `time_unit` must be `"seconds"`.
  - Old key locations are errors that name the new key: root `dt`, `experimental_data.dt`,
    `temporal.*`, `analyzer_parameters.temporal.*`, root `scattering.wavevector_q`,
    `analyzer_parameters.wavevector_q`, and `geometry.stator_rotor_gap` outside
    `analyzer_parameters`.
  - Static and `two_component` templates no longer carry a `geometry` block; a gap
    given outside `laminar_flow` is ignored. The shared check is
    `xpcsjax.config.require_instrument_settings`, and it runs for dict and JSON
    configurations too. `XPCSJAX_VALIDATE_CONFIG=false` does not skip it.
  - `xpcsjax-config --validate` prints `Result: VALID`, `Result: INCOMPLETE` (blank keys
    listed, exit 0, for a draft made from a template) or one `ERROR:` line per problem
    (exit 1). `generate_config`/the CLI take
    `--start-frame`, `--frame-step`, `--time-unit` and `--gap`; the interactive builder asks
    for every setting.
  - Caches: `dt` and `wavevector_q` in cache metadata compare exactly; a cache without
    `dt`, `config_wavevector_q`, the frame window, or any metadata is stale and rebuilt
    from the HDF5 file. A plain NPZ named as the data file must hold exactly the
    configured number of frames, with `t1`/`t2` consistent with `dt`.
  - The closest `wavevector_q` in the file is selected with no distance limit (first on a
    tie) and the difference is logged.
  The remaining `dt` defaults in `service` and `cli/plot_families/simulated.py` were
  removed later (#138). Still open: fit entry points checking the settings before solver
  choice, and the `sync_time_axis` origin rule.
- **The `laminar_flow` and static stratified solve restarts after a status 2, 3 or 4
  stop until a restart gains nothing** (#117). NLSQ's trust-region solve can end with a tiny step or cost change
  away from a minimum and report `converged`; on one 1.2 million row `constant` fit
  the cost was 0.2% high. After such a stop the solve restarts from the result and
  keeps a restart only if it succeeded and its cost is lower by more than `ftol` times
  the cost it replaces; a kept restart that again stops on status 2, 3 or 4 is
  restarted in turn, at most five times. A single restart left that fit 2e-5 above its
  minimum; the chain reaches the streaming minimum (2·cost 293,833.8159 on both
  routes, 1e-10 apart). If no restart is kept the first result is returned as it was,
  and an ordinary error in a restart keeps the best result so far. Costs one
  `least_squares` call per restart, and at least one for every fit that stops on
  status 2, 3 or 4, even when it is already at its minimum; a status 1 fit gets none.
  Checked on the 1.2 million row `constant` fit (3 angles, `dt` free) and on a 19,200
  row `auto` (averaged) fit.
- **PySide6 and pyqtgraph are required dependencies**, as in the conda recipes.
  Every pip install now downloads Qt, and installing fails on a platform without
  PySide6 wheels. The `gui` extra is empty and kept so that older install
  commands still work; `pytest-qt` moved to the `dev` extra. The system check
  now also imports `PySide6.QtWidgets` and `pyqtgraph` and reports an error if
  either is installed but fails to load (for example without libEGL).
- **`NLSQWrapper.fit` (standard direct route) takes a dense per-angle seed as given**
  (#122). A seed `[contrast x n_phi | offset x n_phi | *physical]` with its bounds was
  read as compact (the second contrast became the offset, the offsets joined the physical
  tail). In `individual` per-angle mode (and the static modes) the vector and bounds now
  reach the solver unchanged, and held slots (equal bounds, `fixed_parameters`,
  `active_parameters`) are stripped from the dense layout like from a compact one. In
  `averaged` mode (`auto` picks it from a configurable threshold, 3 angles by default;
  an explicit `averaged` is honoured with any number of angles) the head collapses to
  one shared pair: the mean of the seeds, clipped into the intersection of the
  per-angle bounds. An empty or single-point intersection raises a `ValueError`. In
  `constant` mode the scaling keeps its quantile-frozen value, with equal-bounds holds
  applied. A seed that is neither compact nor dense, together with a held parameter,
  raises a `ValueError` naming both expected lengths (it used to be read as compact).
  The `ValueError` that #119 added for a dense seed with a hold is gone. Compact seeds,
  which `fit_nlsq` and `fit_nlsq_jax` build, are unchanged. The one refusal left for a
  dense seed: a held contrast/offset slot in `averaged` mode, where the angles share one
  pair.
- **Layer 2 (hierarchical) streaming computes its loss, gradient and Hessian in chunks**
  (#98, #104) of `chunk_size` rows, for `laminar_flow` and `two_component` alike.
  The objective and its derivatives equal the previous ones apart from rounding (the
  covariance change below is separate). The input data and the final residual vector
  stay in memory.
- **`two_component` layer 2 reports unknown uncertainties for a nearly singular
  Hessian** (#104). A Hessian that was positive-definite but numerically rank-deficient
  used to give finite uncertainties; it now gives NaN with `covariance_is_placeholder`,
  as `laminar_flow` does. The covariance placeholder after a failed Hessian is now
  all-NaN instead of an identity matrix.
- **`nlsq>=0.8.1` is now required** (from `>=0.7.6`): dropped-chunk detection
  reads nlsq 0.8.1 internals.
- **A very small `sigma` that varies is no longer treated as uniform.** The
  `laminar_flow` and static in-memory (including angle-stratified data), large
  and recovery solves dropped `sigma` when its minimum and maximum differed by
  no more than 1e-8 plus 1e-5 times its size, so a `sigma` of 1e-8 or less could
  differ by a factor of two and still be dropped. Only the relative part (1e-5)
  remains, so such a fit is weighted: parameters, chi-squared and uncertainties
  change. `sigma` that is uniform within that tolerance behaves as before. The
  `use_adapter=True` warning that `sigma` is dropped now also appears for it.
- **A fit whose chunked solver dropped chunks is reported as not converged.**
  This concerns `laminar_flow` and static fits large enough for NLSQ's chunked
  solver (1,000,000 residual rows or more) on the error-recovery path, when
  chunks fail or have an unusable covariance. Such a fit used to read
  `"converged"` with finite uncertainties built from the other chunks. It now
  has `convergence_status` `"partial"` (`success` False; a single fit that is
  `"failed"` stays so, while multi-start reports `"partial"`), `quality_flag`
  `"unknown"`, `NaN` covariance and uncertainties, `covariance_is_placeholder`,
  and in `recovery_actions` an `nlsq_dropped_chunks:` entry for failed chunks
  and one for unusable covariance.
  Fitted parameters and chi-squared do not change.
  A fixed parameter still reports 0.0 uncertainty on a flagged fit, single or
  multi-start. Multi-start keeps the flag, and ranks a successful
  start with no dropped chunk above one that dropped some, even with a higher
  chi-squared. When no start succeeds and some dropped chunks, it does not raise
  and returns the best of those. Fits without a dropped chunk are unchanged.
  Detection reads internals of nlsq 0.8.1
  (`LargeDatasetFitter._finalize_chunked_results`); with an nlsq that lacks
  them, such a fit raises `NLSQInternalsError`.
- **A repeated phi angle keeps its own `sigma`.** When one angle was measured
  more than once and `sigma` differs between the measurements, rows could be
  weighted with another measurement's `sigma`, rows of other angles included: in
  stratified least squares, the in-memory fit on angle-stratified data,
  sequential fits, and non-whitened streaming with the hierarchical layer.
  Whitened streaming raised `ValueError` instead and the fit fell back to
  stratified least squares. Each row now uses its own measurement's `sigma`, so
  parameters, chi-squared and uncertainties can change in those fits, and
  whitened streaming now runs. Where the measurements mask different cells, the
  observed-row count of stratified and in-memory fits can change too. Fits with
  unique angles are unchanged. Repeated angles still share one contrast and
  offset.
- **Out-of-core divides reduced chi-squared by the parameter count its
  covariance used.** With fixed physical parameters it still counted them, so
  reduced chi-squared was too high by a factor (n - p_free) / (n - p_all). It
  now drops slightly in those fits, in `laminar_flow` and the static modes, and
  `quality_flag` can change at a threshold. In a `laminar_flow` fit whose rows
  with a residual outnumber the free parameters but not all parameters, reduced
  chi-squared and covariance were a `NaN` placeholder with `quality_flag`
  `"unknown"`; reduced chi-squared is now finite, and so is the covariance when
  the free parameters are identifiable. `chi_squared`, fitted parameters and,
  in all other cases, the covariance do not change.
- **`laminar_flow` fits that zero some residuals count only the other rows**
  (#93). `reduced_chi_squared` used to divide by every residual row, including
  the zeroed ones. It now divides by the counted rows minus parameters, and the
  covariance uses the same row count, so it rises by about 1/n_t (more where
  `sigma` is masked) and `quality_flag` can change; `chi_squared` and the fitted
  parameters do not. Which rows count:
  - stratified least squares and both streaming branches: off the diagonal with
    a finite `sigma` above 1e-10. Layer 2 uncertainties change where `sigma` is
    masked, and stratified uncertainties change where one masked cell appears in
    several rows.
  - the in-memory fit on angle-stratified data (also the fallback when
    stratified least squares fails): off the diagonal. Rows with `sigma` at or
    below 1e-10 are part of this fit and stay counted. Its uncertainties rise
    with the reduced chi-squared.
  - out-of-core: off the diagonal with `sigma` not `+inf`; rows at or below
    1e-10 stay counted. Its uncertainties already left the diagonal out and
    change only where `sigma` is `+inf`.

  With no degrees of freedom left, these fits report `NaN` reduced chi-squared,
  quality `"unknown"` and `covariance_is_placeholder`. The standard in-memory fit
  on unstratified data, sequential, CMA-ES and `NLSQAdapter` fits are unchanged.
- **Static-mode uncertainties can move too.** The stratified least-squares and
  out-of-core covariance row counts are shared with the static modes: a masked
  or `+inf` `sigma` cell now leaves the stratified count once for every row it
  fills, `+inf` rows leave the out-of-core count, and with no degrees of freedom
  the uncertainties are `NaN`. Static-mode reduced chi-squared still counts all
  rows, so it can stay finite beside those `NaN` uncertainties.
- **Stratified least squares divides reduced chi-squared by the parameter count
  its covariance used.** They differed with the anti-degeneracy controller
  disabled and an explicit `per_angle_mode: constant`.
- **Multi-start reports `"unknown"`, not `"poor"`, for a `NaN` reduced
  chi-squared**, and a start with a `NaN` chi-squared is no longer picked as the
  best one.
- **The unidentifiable `f0` / `f2` uncertainties are now marked wherever they
  appear** (#85). When both are free, `parameters.json` and `nlsq_result.json`
  add `"uncertainty_identifiable": false` to those two entries,
  `simulation_config_fitted.json` lists them under
  `fit.parameters.unidentifiable_uncertainties`, and the GUI inspector and the
  completion log append `(not identifiable)`. The numbers are unchanged, as are
  all other fits. A reader that rejects unknown fields in `parameters.json`
  or `nlsq_result.json` needs to accept the new one.

- **Single-angle `two_component` in-memory fits that the engine route accepts run
  two solvers** (the engine route and `fit_nlsq_multi_phi`) and keep the lower
  chi-squared (a difference within a relative 1e-12 counts as a tie). On
  noiseless single-angle data either one could stop in a worse minimum,
  depending on the CPU. Such fits take longer, results can differ from earlier
  releases, and the kept fit reports its own convergence status. Fits the route
  declines (masked or non-uniform weights, non-unit weights under a robust
  loss, fixed or tied physics) use
  `fit_nlsq_multi_phi` alone.
- **One-angle `two_component` fits now follow the per-angle scaling mode.**
  `fit_nlsq_multi_phi` used to send one angle to the sequential per-angle chain,
  which held contrast and offset at their configured values and reported zero
  uncertainty for them. One angle now runs the same joint solvers as several:
  `individual` and `averaged` fit contrast and offset, and `constant` freezes
  quantile estimates. CMA-ES and multistart use the joint escapes. Parameters
  and diagnostics differ from earlier releases, for declined fits too. Data
  whose true scaling equals the configured values can fit worse than before.

### Fixed

- **Layer 2 reports unknown uncertainties for a nearly singular Hessian** (#98): the
  rank check of the out-of-core route replaces the smallest-eigenvalue test. Some fits
  that showed finite uncertainties now show NaN, marked as a placeholder.
- **Streaming refuses `t1` and `t2` columns that hold different times** (#98). The
  stratified streaming route built its time grid from `t1` alone, so such rows were
  moved or dropped. It now raises `NLSQTimeAxisError`, which is not a `ValueError`,
  with no fallback.
- **A CMA-ES search that stagnates counts as converged** (#99). nlsq 0.8.1 ends
  such a search with `ftol` and counts it as converged; xpcsjax accepted only
  `xtol`, so those fits could read `failed` or `marginal`. They can now read
  `converged`. A run that ends `ftol` or `xtol` without a finite parameter
  vector, chi-squared and fitness is reported with the reason
  `non_finite_fitness` and is not converged.
- **Equal lower and upper bounds fix a physical parameter** (#100). The
  `laminar_flow`, static and `two_component` in-memory fits failed on such
  bounds, and the out-of-core fit counted the parameter and gave it an
  uncertainty. It is now held at that value like a `fixed_parameters` entry: not
  counted, zero uncertainty, and a different starting value is ignored. A
  `fixed_parameters` value that differs from the bounds is an error. In
  `two_component` such a parameter cannot take part in `tied_parameters`; a
  tied child with equal bounds used to be accepted, with its bounds ignored.
- **A CMA-ES search that ends worse than its starting values returns them**,
  marked `"failed"` with `quality_flag` `"poor"` and no covariance. This
  concerns `laminar_flow` and static fits, mainly when the warm start is off or
  fails; the worse values used to be returned, sometimes as `"converged"`.
- **The convergence status comes from the fit whose values are returned.** A
  warm start kept over the search, or used to skip it, is `"converged"` only if
  it converged itself. Values from the CMA-ES refinement step are `"converged"`
  only if that step converged, even when the search before it did; a joint
  `two_component` fit that keeps the search's values needs both.
- **A held parameter reports zero uncertainty everywhere** (#100). This covers
  `fixed_parameters`, `active_parameters` and equal bounds. `two_component`
  used to report `NaN` for it, and so did `laminar_flow` and static fits
  without a measured covariance (global search, multi-start, failed fit).
  `two_component` also reports a zero covariance row and column for it when a
  covariance was measured. A failed fit now carries the held value instead of
  the starting value, or instead of leaving it out.
- **Multi-start reports the free uncertainties when a value is held.** The zero
  variance of the held value used to turn the whole covariance into `NaN`.
- **A held value stays exact** (#100). Averaging the one-angle-at-a-time
  results could move it by about 1e-10, and a shear transform (log or
  centering) rounded it during the solve. A held value is no longer
  transformed. When no angle measured a
  covariance, that fit no longer shows zero covariance rows for held values.
- **`two_component` with every physics parameter held and `per_angle_mode:
  constant` now raises.** Nothing is left to optimize; it used to end `"failed"`
  with `NaN` values. The other modes fit the scaling as before.
- **A `sigma` grid shared by all angles weights every angle** (#94). A grid of
  shape `(n_t1, n_t2)` or `(1, n_t1, n_t2)` was accepted by the `laminar_flow`
  and static-mode fits and then misread: the stratified residuals weighted every
  later angle by the grid's last element, the in-memory fit ignored it and ran
  unweighted, and the CMA-ES, sequential, out-of-core and unwhitened streaming
  fits raised `IndexError` (whitened streaming was already correct). It is now
  broadcast to every angle, so fits given one change value or stop crashing;
  re-run them. A flattened full grid is still accepted. For a single value, the
  in-memory fit ignores any uniform `sigma`, before and after this change, so its
  results do not move; the sequential, out-of-core and CMA-ES fits, which raised
  `IndexError` on one, now apply it. Any other shape that does not match the data
  now raises `ValueError`, such as one value per angle
  `(n_phi, 1, 1)`. This includes layouts holding the right number of values, such
  as `(n_phi, n_t1 * n_t2)` or `(n_phi, n_t1, n_t2, 1)`, which CMA-ES and the
  in-memory fit on unstratified data (always the case below 100,000 points under
  the default `enabled: auto`) weighted correctly before: reshape them to
  `(n_phi, n_t1, n_t2)`.

- **Out-of-core fits (`laminar_flow` and the static modes) move every parameter**
  (#91). This tier, chosen for datasets too large for memory, could return the
  starting `D0` unchanged, report `converged`, and attach a finite uncertainty
  to it. Parameters held at a bound no longer distort the step of the others,
  and a fit that stops because chi-squared cannot be lowered is reported
  `converged` rather than `line_search_stalled`. A fit that stops where a free
  parameter no longer changes the residual is reported `failed`. Rank-deficient
  fits report unknown uncertainties. Re-run earlier fits whose `recovery_actions` list an
  `out_of_core` entry. Fits with weakly determined parameters may now end as
  `max_iter` at the 50-iteration default, which `optimization.max_iterations`
  raises.

- **Large-data `two_component` uncertainties are rank-checked.** When the
  stratified least-squares path recomputed the covariance itself (after an
  accepted anti-degeneracy layer, or when the solver reported none), a
  rank-deficient Jacobian could be inverted anyway and give uncertainties
  orders of magnitude too large. It is now judged as on the other paths: a
  pseudo-inverse when the `f0`/`f2` pair is the only dependency, `NaN`
  otherwise. Some fits that reported unknown uncertainties now report them,
  with the pair marked. Parameters are unchanged.
- **The joint CMA-ES warm-start skip counts observed pixels.** Zero-weight
  pixels were counted, so a masked fit could skip the search even with fewer
  observations than parameters. Some masked fits now run CMA-ES, take longer and
  can end elsewhere. Reported chi-squared is unchanged. A joint fit with no
  degrees of freedom left after a global search is flagged
  `covariance_is_placeholder`.
- **Direct single-angle calls** (not reachable from `fit_nlsq`): the CMA-ES
  search uses the pixels and weights of the local fit, so `NaN` in the excluded
  first frame no longer raises (#86); a covariance taken from CMA-ES counts
  observations only, and is `NaN` and flagged when it is infinite or no
  degrees of freedom remain; and a fit with no degrees of freedom no longer
  skips the search. A `NaN` among the fitted pixels still raises `ValueError`.
- **Masked and equal-weight `two_component` fits work on the streaming tier.**
  NLSQ's streaming optimizer takes no `sigma`, so those fits raised. Masked
  pixels are now left out and a common weight is fitted as plain least squares;
  in `averaged` and `constant` modes uncertainties are NaN
  (`covariance_is_placeholder`) until the streaming covariance has a rank check,
  and uneven weights still raise `NotImplementedError` unless a `contrast`/`offset`
  slot is held. `individual` mode (layer 2) weights every row by its `sigma` and
  reports a rank-checked covariance. Values stored in masked pixels take no part in the fit,
  its scaling estimate or its gradient monitor.
- **Large `laminar_flow` fits in `averaged` and `constant` modes now stream**
  (#88). Eligible fits (per-angle scaling on, no custom
  `group_variance_indices` while layer 3 is on, and one time axis shared by `t1`
  and `t2` with no two times within 1e-15 of each other) no longer fall back to
  in-memory stratified least-squares because they carry `sigma`: data and model
  are divided by `sigma`, and rows with `sigma` at or below 1e-10 or not finite
  are dropped with a warning. Shear weighting is not applied on this path, and
  layer 3 adds no penalty there, so it is reported inactive.
  Uncertainties are rank-checked and reported as unknown when they cannot be
  determined. A fit that stops at the iteration limit reports `max_iter`; one
  whose solver phase fails falls back to stratified least-squares.
  Results can differ from the stratified ones. In design-stage measurements on
  synthetic data, peak memory was lower than the in-memory solver's, but it
  still grows with the data. Streaming fits that do fall back now record
  `fallback_occurred` and `fallback_reason` in `device_info`.
- **`two_component` covariance with jax 0.12.1 / nlsq 0.8.1.** For a
  rank-deficient Jacobian nlsq either returns an all-`inf` covariance or accepts
  one whose degenerate entries can be wrong by orders of magnitude. When the
  solver returns its Jacobian and cost, xpcsjax now checks the rank itself. It
  computes `pinv(J^T J)` from the other columns only when the `f0`/`f2` pair is
  the single dependency and coefficients hidden within round-off would leave the
  other parameters' entries unchanged. In every other rank-deficient case the
  covariance and uncertainties are `NaN` and `covariance_is_placeholder` is set.
  This includes fits whose Jacobian columns differ so much in size (about 1e14)
  that round-off could hide a coupling.
  When `f0` and `f2` are both free and report
  uncertainties, `nlsq_diagnostics["covariance_unidentified_parameters"]` names
  them: only `f0*exp(-f1*f2)` is identifiable, so their individual uncertainties
  are not meaningful.
- Masked (zero-weight) pixels no longer count as observations in the sequential
  `two_component` covariance and reduced chi-squared (the path now used only
  without a config), including its CMA-ES solve and data with no far-lag noise
  estimate; when masking leaves no degrees of freedom both are `NaN`, as is the
  chi-squared of such a solve with neither a noise estimate nor degrees of
  freedom. A sequential fit in which any angle lacks a usable covariance reports
  `NaN` physics uncertainties, instead of zero or a mean over the other angles.
- A sequential `two_component` solve that produced no fit reports a `NaN`
  chi-squared instead of zero. In the one-angle comparison, a second solver that
  fails leaves the engine-route result in place.
- A homodyne fit that moved but has a non-finite solver covariance is reported as
  converged with an unknown (`NaN`) covariance instead of failed, after retrying;
  the attempt with the lowest solver cost is kept, also when a later retry raises.
  With an unusable covariance, a solve the solver reports as unsuccessful is
  failed; one that stops at its evaluation limit with a finite candidate and cost
  is reported `max_iter` before the covariance is checked. This now also
  covers a finite covariance with a zero variance, previously reported as
  converged. An unsuccessful solve with a usable covariance is reported as
  before. `on_iteration` indices stay non-decreasing across those retries.

## [0.1.8] - 2026-09-16

### Added

- **Mode-agnostic fit-quality metric `nrmse`** (`xpcsjax/service/fit_quality.py`),
  attached by `service.fit.run_fit` (CLI and GUI) under
  `nlsq_diagnostics["fit_quality"]` and surfaced as top-level `nrmse` /
  `sigma_source` in `nlsq_result.json`. `reduced_chi_squared` is not comparable
  across modes (homodyne: `sum((r/sigma)^2)/dof` over the full matrix with a
  constant `sigma = 0.01` placeholder when the data carry no uncertainties;
  `two_component`: unweighted SSR over the off-diagonal/t>0 mask divided by a
  far-lag noise-variance estimate). `nrmse = sqrt(SSR/n_valid) / std(c2_data)`
  over the same `t>0`, off-diagonal mask for every mode, evaluated on the
  fit-time model; the denominator is a data statistic, so a collapsing fitted
  contrast cannot improve it. Advisory only — `quality_flag` still follows
  `reduced_chi_squared`. `sigma_source` names what `reduced_chi_squared` was
  normalized with (`data` / `default_constant_0.01` / `far_lag_estimate`).

### Changed

- **`xpcsjax.cli.config_template.validate_config` renamed to
  `validate_config_file` and returns a `ValidationReport`** (was a `bool`
  that also printed). Printing now happens only in the `config_generator`
  command layer; `xpcsjax.service.config.validate_config(dict)` is
  unchanged. (codebase review item F2)

- **GUI: cancelling a fit no longer blocks the UI thread.**
  (`xpcsjax/gui/ipc/handle.py`, `controllers/fit_queue.py`, item A10)
  `WorkerHandle.cancel()` signals the worker and drives the
  join → SIGKILL escalation from a `QTimer` (poll 250 ms, escalate 5 s, give
  up 7 s), emitting `reaped`; the previous fully synchronous sequence
  (up to ~9 s per worker) survives only for the atexit/close-event path,
  where no event loop runs. Cancelling a worker that has just exited still
  reaps it and emits `reaped`.

- **Heterodyne config classes renamed** `ParameterManager` →
  `HeterodyneParameterManager`, `ParameterSpace` →
  `HeterodyneParameterSpace`, `ValidationResult` →
  `HeterodyneValidationResult` (`xpcsjax/config/heterodyne_*.py`, item F1).
  The old bare names remain importable as aliases for one release.

- **Retired the "xpcsjax is NLSQ-only; Bayesian sampling is permanently out of
  scope; use the upstream `homodyne` package" scope statement.** Removed from
  the four config templates, the `xpcsjax --help` / `xpcsjax-config` text, the
  module docstrings that restated it, and the user / developer docs. The
  ``method != "nlsq"`` guard in `xpcsjax/data/optimization.py` stays (its
  message now reads `Unsupported optimization method: ...; only 'nlsq' is
  implemented.`).

- **`repair_nan_values` (quality control) now defaults to `False`.**
  (`xpcsjax/data/quality_controller.py`) Median-filling non-finite `c2_exp`
  values reaches the fit indistinguishable from measured data; it must now
  be enabled explicitly via `quality_control.repair_nan_values: true`. When
  enabled, each repair now logs at WARNING with the count of values
  replaced, instead of being silent at DEBUG. None of the four shipped
  config templates set this key, so they all pick up the new default. Also
  removed `_repair_scaling_issues` (and its `repair_scaling_issues` config
  field) entirely: its mean-based heuristic divided/multiplied the whole
  `c2_exp` stack by 10/100, which its own comment already documented as
  capable of corrupting valid raw-count data — no safe setting existed.

- **Non-finite floats (`NaN`/`+-Inf`) in persisted JSON now always encode as
  `null`, never the strings `"Infinity"`/`"-Infinity"`.** (`xpcsjax/io/json_utils.py`)
  `io.json_safe`/`json_serializer` previously encoded `+-Inf` as those strings
  while `service.persist` (a separate, now-deleted copy of the same sanitizer)
  encoded both `NaN` and `+-Inf` as `null` — so a diverged/degenerate fit's
  `nlsq_result.json` (via persist) and its `parameters.json`/
  `analysis_results_nlsq.json`/`convergence_metrics.json` siblings (via
  `io.nlsq_writers`, in the same output directory) disagreed on the same
  value. `io.json_safe` is now the single sanitizer (`service.persist`
  delegates to it); any downstream JSON reader that special-cased the
  `"Infinity"` string convention should treat `null` as the non-finite
  sentinel for both NaN and +-Inf.

- **`core/` and `config/` dead-code and duplication cleanup (codebase review,
  no numerical or CLI-facing behavior change unless noted).** Removed
  unreachable `except ImportError` shims for in-package/hard-dependency
  modules (`config/parameter_manager.py`'s physics-validator fallback and its
  dead `_validate_physical_constraints_fallback`, `config/manager.py`'s
  logging fallback, `core/diagonal_correction.py`'s JAX/scipy shims,
  `core/physics_factors.py`'s `jnp = np` fallback) and dead diagnostics
  (`core/jax_backend.py`'s always-zero `_fallback_stats`). Consolidated the
  homodyne/heterodyne physics-validator machinery
  (`ConstraintSeverity`/`PhysicsViolation`/`ConstraintRule`/severity-priority
  ordering/the non-finite predicate) into a new shared
  `config/physics_validation_base.py`; the two sibling modules keep their own
  constraint tables and differing defaults. Added
  `AnalysisMode.try_parse()` (non-raising sibling of `.parse()`) and a
  `config/types.py::dict_section()` helper, replacing ~10 independently
  reimplemented mode-string / config-section-normalization sites across
  `config/manager.py`, `config/parameter_manager.py`, `core/models.py`,
  `core/homodyne_model.py`. Extracted `ConfigManager._load_scaling_values`
  / `_filter_active_parameters` / `_drop_fixed_parameters` from
  `get_initial_parameters`, and `heterodyne_parameter_space.py::_validate_tie`
  from `_apply_tied_parameters`'s per-tie loop, to reduce cyclomatic
  complexity; both keep every prior code path and error/warning message
  string identical. Renamed the heterodyne-specific
  `ParameterManager`/`ParameterSpace`/`ValidationResult` classes (which share
  a name but not a contract with their homodyne counterparts) to
  `HeterodyneParameterManager`/`HeterodyneParameterSpace`/
  `HeterodyneValidationResult`, keeping the old names as module-level aliases
  for one release. One small behavior change:
  `heterodyne_parameter_space.py`'s `parameter_space` section lookup
  (previously a bare `config_dict.get("parameter_space") or {}` with no
  type guard) now goes through `dict_section()`, so a wrong-type
  `parameter_space` value logs a warning and degrades to `{}` instead of
  raising `AttributeError` on the first `.get()` call downstream.

### Removed

- **`xpcsjax/data/performance_engine.py` (`PerformanceEngine`,
  `AdaptiveChunker`, `MultiLevelCache`, `MemoryMapManager`) — never
  constructed anywhere in the package.** Also removed the dead `MemoryPool`
  class and unused `AdvancedMemoryManager` methods, and the
  `quality_control.repair_scaling_issues` and
  `performance.performance_engine_enabled` config keys that gated the
  deleted code; the only remaining knob under `performance` is
  `memory_pressure_monitoring`.

### Fixed

- **APS-U loader no longer mislabels data after a bad bin index.**
  (`xpcsjax/data/hdf5_readers.py`, codebase review 2026-09-15 item A1) An
  out-of-range correlation-matrix bin index used to skip the matrix but not
  its `(q, phi)` pair, so every later matrix carried the next pair's labels,
  and the follow-up count mismatch truncated on a warning. Both now raise
  `XPCSDataFormatError` (the APS-old reader already did).

- **NPZ cache is keyed to its source HDF5 file; a changed source is a cache
  miss, not an error.** (`xpcsjax/data/npz_cache.py`, `xpcs_loader.py`;
  items A2 + review follow-up) `cache_metadata` now records
  `source_file`/`source_size`/`source_mtime_ns`. A name or size mismatch
  raises `CacheStaleError` internally, which the loader turns into a WARNING,
  an HDF5 re-read and a cache rewrite; an mtime-only mismatch (a
  content-preserving `cp`/`rsync`/restore) warns and serves the cache.
  Caches written before this release lack the keys and are served with a
  warning. A cache reused as the `data_file_name` (`.npz` override) is not
  validated against itself.

- **CLI `--initial-*` overrides can no longer be silently dropped.**
  (`xpcsjax/cli/config_handling.py`, item A11) When the active-parameter
  resolver fails, the CLI raises `ValueError("cannot apply --initial-*
  overrides ...")` instead of warning and running the fit on the YAML values
  the user overrode.

- **L3's CV penalty is now differentiable at uniform per-angle groups (and
  L2's gradient sees live L5 shear weights).**
  (`xpcsjax/optimization/nlsq/adaptive_regularization.py`,
  `strategies/hybrid_streaming.py`) The L3 CV² regularizer went through
  `jnp.std`, whose gradient is `0/0 = NaN` for a uniform per-angle group —
  every group is uniform at the quantile-seeded x0, so that block's gradient
  was NaN from the first L-BFGS step and those parameters never moved on the
  streaming L2 path. CV² is now `var/mean²` (identical value, smooth
  gradient). (Also fixed in this release: the jitted `value_and_grad` had
  captured the shear weighter's weight table as a trace-time constant,
  freezing the phi0 feedback at iteration 0; the weights are now a traced
  argument.)

- **Homodyne (`static_*` / `laminar_flow`) uncertainties follow the same
  one-rule covariance contract as heterodyne; three Critical audit findings
  closed.** (F1) The laminar wrapper never honoured `covariance_is_placeholder`:
  the hybrid-streaming L2 and stratified-LS accepted-L2 branches returned an
  identity covariance that was expanded and shipped as `sigma = 1.0` for every
  parameter. (F2) `recovery.safe_uncertainties_from_pcov` floored every
  singular / null-space / non-finite variance to `1e-5` on every wrapper path
  (a fabricated "known" uncertainty on exactly the directions the solver could
  not determine). (F3) The early `OUT_OF_CORE` branch (first strategy check)
  handed the compact `[contrast, offset | physics]` x0 to the per-angle kernel,
  which sliced physics slots as scaling (chi2 ~ 1e13, negative covariance
  diagonal). Now: every homodyne strategy (`strategies/stratified_ls.py`,
  `strategies/out_of_core.py`, `strategies/hybrid_streaming.py`, the wrapper's
  standard path) applies `covariance.finalize_covariance` to the REDUCED solver
  covariance before fixed-slot restore / scaling expansion and sets
  `info["covariance_is_placeholder"]`; the wrapper honours it (all-NaN
  uncertainties + `nlsq_diagnostics["covariance_is_placeholder"]` on every
  `OptimizationResult`, including the out-of-core direct returns), and
  otherwise reports `sqrt(diag)` with NaN for non-finite / negative variances
  and exact `0.0` only for structural rows (fixed physical slots, frozen
  constant-mode scaling) — no floor. The stratified-LS host recompute no longer
  pseudo-inverts a singular JᵀJ; the streaming plain branch no longer
  substitutes an identity for a missing / singular `pcov`; the failed-fit
  sentinels (`core.py` adapter+wrapper failure, `_cmaes_failed_result`) and
  `multistart.py`'s absent-best-covariance case return NaN + flag instead of
  zeros + identity; the sequential per-angle path marks zero-Jacobian
  directions NaN before the inverse-variance combination (excluded, not
  weighted as infinitely precise) and reports NaN for a parameter unknown at
  every angle. The early `OUT_OF_CORE` branch expands the compact x0 with the
  same `expand_per_angle_parameters` the `>= 1 M` recheck branch uses.
  `tests/parity/_golden/laminar_flow_end_to_end.npz` had only its `diag_keys`
  field updated for the new diagnostics key (recorded numerics untouched).
- **Heterodyne `two_component` uncertainties are now computed by one estimator and
  one failure rule on every path.** Three divergences found by the 2026-09-15
  covariance audit are closed via the new shared `optimization/nlsq/covariance.py`:
  (1) the in-memory engine route (`fit_two_component_via_engine`, the default
  `< 1 M`-point path) let nlsq scale its covariance by the PADDED,
  diagonal-masked residual length, so its uncertainties were smaller than
  `fit_nlsq_multi_phi`'s for the same problem by
  `sqrt((n_valid − p)/(ysize − p))` (2.7 % on the test fixture, ~1/(2 n_t) plus
  chunk padding on real data); the covariance is now rescaled post-solve onto
  the `n_phi (n_t−1)(n_t−2)` valid observations (`rescale_covariance_dof`; the
  solve itself is untouched) and `nlsq_diagnostics["covariance_dof"]` records
  the counts. (2) A non-real covariance — nlsq's all-`inf` singular marker (was
  shipped as `inf` sigma with no flag on the in-memory paths), a pseudo-inverse
  whose unidentified directions read as exactly `0.0` variance (hybrid-streaming
  plain branch, stratified-LS plain recompute), or a missing streaming `pcov`
  (was silently replaced by an identity) — is now all-NaN with
  `nlsq_diagnostics["covariance_is_placeholder"] = True` everywhere
  (`finalize_covariance`, applied in `build_result_from_nlsq`, the engine route,
  the streaming plain branch and every stratified-LS branch). (3) The
  stratified-LS host recompute (accepted L2/L3 and adapter-returned-no-covariance)
  now robust-scales the residual/Jacobian on `config.loss` exactly as nlsq's
  `curve_fit` does (`gauss_newton_covariance`, verified against nlsq's own
  `scale_for_robust_loss_function` for all five losses), so an accepted-layer
  popt and an adapter popt are judged by the same estimator; the pinv fallback
  is gone from that branch too. This is a consistency alignment, not a
  reproduced numeric error: on the synthetic fixtures (unweighted residuals
  ~1e-3 ≪ `f_scale = 1`) the robust scaling is the identity to ~1e-6 relative,
  and it only departs from the plain-SSR estimator when scaled residuals reach
  O(1) (e.g. sigma-weighted fits) — unverified on real data. The
  hybrid-streaming path minimises the plain SSR by design, so its
  `pinv(JᵀJ)·SSR/(n−p)` is the matching estimator for its own objective (its
  null-space / missing-`pcov` cases now fall under rule (2)). Homodyne paths
  are unchanged by this entry (their own audit findings are tracked separately).
- **Homodyne angle-stratified fits (auto for ≥100 k multi-angle points) no longer
  fit the c2 diagonal.** `wrapper.py`'s per-point (full-copy) stratified model
  branch evaluated the theory at `t1 == t2` as `offset + contrast` and compared
  it with the loader's diagonal-corrected data, while the non-stratified branch
  applies `apply_diagonal_correction` to the theory and the engine residual
  (`strategies/residual_jit.py`) masks `t1 == t2`. The optimizer distorted the
  physics to chase those lag-free points (120 k-point synthetic: off-diagonal
  SSR 5.45 vs 0.03 on the standard path, `D0` 1319 vs 1000). The stratified
  branch now zeroes the diagonal residual, matching `residual_jit`; reported
  `chi_squared` on that path is therefore the off-diagonal SSR (the masked
  points still count in `n_data`, so `reduced_chi_squared`'s dof is unchanged,
  as on the `residual_jit` path). This changes
  `laminar_flow` / `static_*` fit results on large datasets (it is a deliberate
  departure from the upstream homodyne behaviour, which fit the diagonal).
- **Heterodyne fitted/residual plots were evaluated one `dt` off the fit-time
  grid.** `viz.nlsq_plots._evaluate_c2_per_angle` fed the loader's `t1` (origin
  0) to the adapter kernel, while the heterodyne fit runs the stateful
  `HeterodyneModel` at `t_start = dt`. Negligible at ~1000 frames, decisive on
  short grids. The evaluator now builds the same model the fit ran; the NRMSE
  metric reuses it for every mode. `HeterodyneModel.from_config` also tolerates
  present-but-null YAML sections (`scattering: null`).
- **Heterodyne `two_component` ≥1 M stratified-LS path reported `uncertainty = 1.0`
  for every parameter when the `execute_layers` L2 hierarchical candidate was
  accepted.** Two defects: the driver tagged the identity placeholder only under
  `nlsq_diagnostics` (nested), so the result builder's NaN guard never saw it;
  and the branch used an identity placeholder at all. The builder now honours the
  flag in both locations, and the accepted L2 branch computes the same
  host-`jacfwd` Gauss-Newton covariance (`s² (JᵀJ)⁻¹` at the L2 `popt`,
  data-only residual) the L3-only branch already used, so `result.uncertainties`
  are real. `_chunked_jacfwd_dense` now fills a preallocated Jacobian instead of
  concatenating column blocks, halving the host-memory peak of that recompute.
  Two behaviour changes on the accepted-layer covariance recompute branches
  (accepted L2 *and* accepted L3-only): a singular `JᵀJ` no longer falls back
  to `np.linalg.pinv` (which reports unidentified directions as exactly zero
  variance), and the recompute is skipped on every adapter-less branch when the
  dense Jacobian would exceed the `select_nlsq_strategy` memory budget; both
  cases return all-NaN uncertainties tagged `covariance_is_placeholder=True`
  instead of a number. Large-N L3 fits that previously received (pinv or
  full-budget) uncertainties therefore now report NaN with the flag set;
  parameters are unaffected. The plain adapter-returned-no-covariance fallback
  keeps its pinv fallback (mirrors laminar's `strategies/stratified_ls.py`).
- **`NLSQWrapper.fit`'s two out-of-core (`OUT_OF_CORE`, >75% RAM) return
  paths — the initial strategy decision and the post-stratification
  recheck — had drifted on `reduced_chi_squared`'s DOF for a static
  (`static_anisotropic` / `static_isotropic`) analysis mode with an explicit
  `per_angle_mode: "constant"` token.** The initial branch resolved the token
  with the plain (non-pinned) resolver, reporting DOF = `n_physical` (3 for a
  3-physical-parameter fixture); the recheck branch already used
  `resolve_per_angle_mode_static_pinned`, which pins static modes to the dense
  `individual` layout regardless of the requested token, reporting
  DOF = `n_physical + 2*n_phi` (13 for `n_phi=5`) for the identical dense
  `popt`. Both branches are now one function
  (`wrapper_out_of_core_route.run_out_of_core_route`) using the pinned
  resolver, so this can't drift again; the initial branch's DOF for this case
  moves from 3 to 13 (the bug), matching the recheck branch's pre-existing
  (correct) value. Also re-raises `MemoryError` from the >=1 M stratified-LS
  route instead of falling through to the dense in-memory `curve_fit_large`
  path, which needs strictly *more* memory than the route that just OOM'd.

## [0.1.7] - 2026-09-04

### Changed

- **NLSQ floor raised to `nlsq>=0.7.6`** (from `>=0.6.10`) across
  `pyproject.toml`, `.pre-commit-config.yaml`, the runtime dependency check in
  `runtime/utils/system_validator.py`, the conda recipes under
  `conda-recipe/`, and the documentation that quotes the pin. `uv.lock`
  re-resolved. Follows the bump procedure in
  `docs/source/development/nlsq_integration.rst`.
- **`conda-recipe/nlsq/meta.yaml` updated to nlsq 0.7.6.** The 0.7.5 step in
  this line added the `optimistix >=0.1.0` core dependency (introduced
  upstream in 0.7.4) and restored the upstream `pyside6 >=6.10.0` floor now
  that conda-forge ships PySide6 6.11.2 (the recipe previously relaxed it to
  `>=6.4.0` because conda-forge topped out at 6.9.3). 0.7.6 changes neither
  the dependency set nor the `nlsq` / `nlsq-gui` entry points, so only the
  version, source URL, and sha256 moved.
- **`make verify` now reports zero warnings** (was 10). Three upstream nlsq
  warnings were filtered at the narrowest scope that is honest for each:
  `RuntimeWarning: Optimization may be stagnant` is a global
  `filterwarnings` entry, because
  `ConvergenceMonitor.detect_stagnation` fires exactly when a trust-region
  solve has converged (`relative_variance < threshold or grad_stagnation`) and
  so is never actionable; the two `NumericalStabilityGuard` warnings
  (`Ill-conditioned Jacobian`, `Could not compute SVD for condition number`)
  are scoped to `tests/optimization/test_fixed_parameters_integration.py`
  via `pytestmark`, since pinning a parameter collapses its bounds to zero
  width and leaves a structurally-zero Jacobian column by design — an
  ill-conditioned Jacobian remains a real signal everywhere else.

### Notes

- `optimistix` now resolves into `uv.lock` transitively via nlsq, so the
  long-deferred `jaxopt` → `optimistix` migration for the L2 hierarchical
  warm-start (`optimization/nlsq/hierarchical.py`) no longer requires adding a
  new dependency — only a direct declaration in `pyproject.toml`. `jaxopt`
  remains the code path in use; nothing was migrated.

## [0.1.6] - 2026-08-30

### Fixed

- **Negative-dominant `D_offset` now detected in physics validators.** The
  `D_offset`/`D0` overfitting checks only compared `ratio > 0.5`, missing the
  symmetric case where a large-magnitude *negative* offset dominates `D0`
  (e.g. `D_offset_ref/D0_ref = -0.503` in a real C045 `two_component` fit,
  implying a negative diffusion coefficient at early times). Both checks now
  compare `abs(ratio) > 0.5` (#75).
- Resolved mypy hard-gate failures on main (CI run 33300386957): explicit
  type annotations for union-typed locals in `fallback_chain.py`,
  `recovery.py`, and `validation.py`, plus a new `AngleGroup` `TypedDict` in
  `chunking.py` replacing an overly-loose `dict[str, Any]` (#73).
- **Duplicate `HeterodyneModel` class name.** Two unrelated classes shared
  the name — `core/heterodyne_model.py`'s `PhysicsModelBase` adapter and
  `core/heterodyne_model_stateful.py`'s public stateful model — so
  `from xpcsjax.core.heterodyne_model import HeterodyneModel` and
  `from xpcsjax.core import HeterodyneModel` silently returned different
  classes. Renamed the adapter to `HeterodynePhysicsAdapter` across every
  real call site; the public `xpcsjax.core.HeterodyneModel` export is
  unaffected (#71).
- **Stratified-LS (>=1M point) diagonal-exclusion mask** compared indices
  into two independently-built `np.unique()` arrays instead of the actual
  `t1`/`t2` values, wrongly zeroing real off-diagonal points and keeping
  true diagonal ones (#71).
- **Hybrid-streaming `per_angle_mode="constant"` fallback index
  misalignment.** In the quantile-estimation-failure fallback, L3's
  regularization group indices and L4's gradient-collapse-monitor watched
  indices were resolved via the literal `per_angle_mode_actual` string
  instead of the real 2-param `[contrast_mean, offset_mean, *physical]`
  layout the fallback actually uses, watching the scaling head as if it
  were physics (#71).
- **`coerce_finite_float` no longer silently coerces a stray YAML boolean**
  (e.g. a typo'd `max: true`) to `1.0`/`0.0` at the shared bounds/values
  validation boundary (#71).
- **Degenerate 1-frame Siegert-ceiling check no longer reads the excluded
  `tau=0` diagonal spike.** The `matrix.shape[1] <= 1` fallback branch in
  `data/filtering_utils.py` and `data/validation.py` read `diagonal[0]`
  into the check instead of skipping it, reintroducing the anti-pattern the
  surrounding code otherwise avoids (#71).
- 19 correctness gaps closed in the NLSQ fitting workflow and 6 more across
  config/core/viz, found via independent step-by-step audits that traced the
  NLSQ workflow and `docs/diagrams/architecture.md` against the real code.

### Removed

- ~7800 lines of confirmed-dead code removed repo-wide (ponytail-audit).

### Documentation

- Config examples across the documentation now match the shipped YAML
  templates exactly — bounds format, key nesting, and the heterodyne
  physics/scaling parameter layout — instead of several invented shapes
  that a reader could not actually load (#70).
- Theory prose terminology and notation cleaned up: dropped the "diffusion
  integral" label for `D(t1,t2)` (referred to by symbol only, alongside
  `J(t)`), and aligned Sphinx theory notation with the README (#69, #70).

### Dependencies

- `nlsq` bumped 0.7.1 → 0.7.4 and `evosax` bumped 0.2.0 → 0.3.1 in
  `uv.lock` and the conda recipe (`conda-recipe/xpcsjax/meta.yaml`); host
  `setuptools` floor raised to `>=77` to match evosax 0.3.1's build
  requirement (#74).

## [0.1.5] - 2026-08-25

### Added

- **`fixed_parameters` / `active_parameters` support across every NLSQ execution
  tier** (#55, #57, #59). A user can now freeze named physical parameters or
  restrict the optimized set for `NLSQWrapper.fit()`, `NLSQAdapter.fit()`, the
  CMA-ES escape, and the sequential, out-of-core, stratified-LS, and
  hybrid-streaming tiers alike — `resolve_optimized_physical_parameters` computes
  a single mask-based strip/restore descriptor threaded through all of them, so
  the free-parameter subset stays consistent regardless of which tier a fit
  dispatches to. Unknown names in either config key raise `ValueError` instead of
  silently narrowing or ignoring the request.
- **`tied_parameters` is now homodyne-invalid, not silently ignored.** Homodyne's
  `ParameterSpace`/`ParameterManager` have no tie/DOF-reduction mechanism (it is
  a `two_component`-only feature); configuring `tied_parameters` on
  `static_anisotropic`/`static_isotropic`/`laminar_flow` now raises `ValueError`
  at construction instead of silently producing two fully independent free
  parameters.
- **Heterodyne hybrid-streaming L2 now reports a real Hessian-based covariance**
  (`2*sigma^2*H^-1`, pseudo-inverse fallback on a singular Hessian) in place of
  the previous identity placeholder, mirroring the `laminar_flow` fix. Falls back
  to identity with `covariance_is_placeholder=True` only when the Hessian itself
  is non-finite.

### Fixed

- **`tied_parameters` alias/canonical name collisions are now rejected, not
  silently last-writer-wins**, across six config-load sites: the heterodyne
  `_apply_tied_parameters`, `_apply_initial_parameters`, `_apply_fixed_parameters`,
  `_apply_parameter_space_bounds`, and the homodyne `ParameterManager`'s bounds
  loader (#67). A config that names both a parameter's public alias (e.g.
  `v_beta`) and its internal canonical name (`beta`) as separate entries — for
  example `tied_parameters: {beta: v_beta, v_beta: D0_ref}` — previously
  collapsed to whichever entry a dict comprehension processed last, dropping one
  tie/bound/fixed-value with no diagnostic; all now raise `ValueError` on
  collision.
- **`active_parameters` typos now raise, matching `fixed_parameters`.**
  `resolve_optimized_physical_parameters` validated `fixed_parameters` names
  strictly but had no equivalent check for `active_parameters`, so a typo'd name
  silently narrowed the optimized set instead of erroring.
- **Heterodyne stratified-LS no longer attempts a doomed OOM allocation before
  falling back to the Layer-2 escape.** At `per_angle_mode=individual` with
  enough angles, the unconditional baseline `trf` solve's dense Jacobian sizing
  didn't account for the per-angle scaling tail, so a fit that was always going
  to need the hierarchical escape first tried (and failed) a multi-tens-of-GB
  allocation, wasting time and logging a misleading error. A pre-flight memory
  estimate now skips straight to the escape when the baseline solve would exceed
  budget and the escape can pick up from `p0_full` anyway.
- **Cached `t1`/`t2` arrays are now always recomputed from the current `dt`
  convention** instead of trusted verbatim from a `.npz` cache. The dt
  fingerprint check only fired when the cache carried dt metadata, so a
  cache built by an older xpcsjax version or an external converter (no dt key)
  passed silently and could desync frame-0 alignment against a cache-free run.
- **Scalar `per_angle_scaling` contrast/offset values are no longer dropped.**
  `get_initial_parameters()` only injected list-typed contrast/offset values,
  so a `two_component` config writing a bare scalar (documented as equivalent to
  a length-1 list) hit a `KeyError` in simulated-data plot rendering; scalars are
  now normalized to length-1 lists at both injection sites.
- **CI stability**: retry workflow hardened against starvation and
  false-positive cancellations, the runner-cancellation label mismatch (GitHub
  reports a runner-killed step as `failure`, not `cancelled`) is now handled,
  and the Ubuntu test matrix is sharded to cut per-shard wall time (#65, #66).

## [0.1.4] - 2026-08-13

### Fixed

- **`nlsq_result.npz` now carries `c2_exp`/`c2_fitted`/`residuals`/`t1`/`t2`/`phi_angles`/`wavevector_q`**.
  `save_results_npz` previously wrote only scalars, parameters, and
  covariance — the raw `(n_phi, n_t1, n_t2)` correlation surfaces (and the
  scattering wavevector needed to interpret them) a user needs for
  downstream re-analysis were only ever written to
  `plots/simulated_data/c2_fitted_data.npz`, and only when plotting was
  enabled. `service/persist.py::merge_fitted_c2()` now folds those
  already-computed arrays into the primary NPZ (best-effort, mtime-guarded
  against stale leftovers from a previous run in the same output directory)
  after plotting runs, for both the CLI and the GUI worker.
- **Whole-codebase module-review sweep: 18 findings fixed across 12 modules**
  (2 confirmed HIGH blockers + 16 advisory). Highlights: `ParameterSpace.from_config`
  crashed on a blank `parameter_space:` YAML section; public `xpcsjax.HeterodyneModel`
  resolved to the no-arg `PhysicsModelBase` adapter instead of the documented
  stateful model used by every production heterodyne path and the test suite.
  Advisory fixes span CLI persistence logging, config parameter-name aliasing,
  path-traversal-check de-duplication, an OOM-risk unbounded residuals scatter
  plot, and more.

## [0.1.3] - 2026-08-09

### Fixed

- **Deep-RCA whole-codebase debug audit: 21 confirmed bugs across 24 files** (#49, #50). Highlights:
  - `wrapper.py` / `strategies/stratified_ls.py`: a DOF-correction truthiness bug understated reduced-$\chi^2$/`quality_flag` when the `anti_degeneracy` config section is absent but averaged/individual scaling is still active.
  - `heterodyne_core.py`: the CMA-ES warm-start auto-skip compared raw (non noise-normalized) SSR/dof against a threshold meant for noise-normalized reduced $\chi^2$, silently defeating the global escape on genuinely poor basins; added a missing weights/data shape guard in `_fit_cmaes`.
  - `jax_backend.py`: `validate_backend()`'s self-test used `jax.grad` on a matrix-output function, so `gradient_support` was always `False` even on a working JAX install; fixed to use `jacobian`, resolving the downstream always-`ImportError` fallout in `model_mixins.py`.
  - `anti_degeneracy_controller.py`: Layer 2 (`HierarchicalOptimizer`) was constructed mode-blind, reporting active even in `averaged`/`constant` mode where its hard-coded individual-mode layout is unusable; construction is now gated on the resolved per-angle mode.
  - `hierarchical.py`: outer-loop convergence was gated on absolute parameter change instead of the already-computed relative change, making convergence unreachable for parameters spanning 6+ orders of magnitude.
  - `adaptive_regularization.py`: the CV-safe-divide fix sanitized the numerator as well as the denominator, silently changing the near-zero-mean fallback value and killing the L3 regularization penalty exactly where it is needed; corrected to sanitize only the denominator (applied to all three CV sites: `adaptive_regularization.py`, `heterodyne_core.py`, `heterodyne_stratified_ls.py`).
  - `strategies/sequential.py`: `combine_angle_results` used a scalar per-angle weight for `combined_params` while `combined_cov` used an unmasked per-parameter inverse-variance weight, an internally inconsistent pairing; both now share the same masked/floored weight matrix.
  - `data/performance_engine.py`: `MultiLevelCache` disk writes were not serialized per key (unsynchronized `"wb"` opens race); fixed via atomic temp-file + `os.replace`.
  - `data/memory_manager.py`: `cleanup_virtual_memory()` deleted files by a shared filename-prefix scan instead of tracking self-created files, risking deletion of another live instance's mmap-backed file.
  - `config.py`: `NLSQConfig.from_dict()` crashed (instead of degrading to default) on an explicit YAML `null` for non-`Optional` numeric fields.
  - GUI: `project_panel.py` / `result_presenter.py` rendered a NaN parameter with the same "—" sentinel as "run has no such parameter," silently defeating the comparison-view diff marker; both now render `"NaN"` distinctly.
  - Smaller fixes: an unguarded `end_frame` `KeyError` in `HeterodyneModel.from_config`, an unbounded `lscpu` subprocess call (hang risk) in `device/cpu.py`, an uncommented empty `except FileNotFoundError` flagged by CodeQL, and unlogged `fast_chi2_mode` subsampling in `out_of_core.py`.
  - Verification: ruff clean, mypy clean (0 issues, 198 files), full suite green (2628 passed, +6 new regression tests, 0 failures).

## [0.1.2] - 2026-08-06

### Added

- **Heterodyne `tied_parameters` equality constraints** (#27, #30). Support for
  user-configured parameter tying across components and angles in `two_component`
  fits. Tied parameters are constraint-reduced during NLSQ optimization and
  automatically expanded back to full 14-parameter blocks (`expand_reduced_result`)
  across all execution paths (`individual`, `averaged`, `constant`, `stratified-LS`,
  `hybrid-streaming`).
- **`XPCSDataLoader` context manager support** (#40). `load_xpcs_data` now uses
  a `with` statement for `XPCSDataLoader`, ensuring proper cleanup of underlying
  HDF5 handles, `PerformanceEngine`, and `AdvancedMemoryManager` background threads on completion or failure.

### Changed

- **`datashader` is now a required dependency**, enabling fast visualization paths by default without requiring the optional `[viz-fast]` extra.
- **Removed unused dependencies** (`scikit-learn`, `cloudpickle`, `interpax`) from `pyproject.toml` (#26).

### Fixed

- **Deep-RCA multi-agent correctness & stability audit across core modules**:
  - **`xpcsjax/optimization/` (29 confirmed bugs, #37, #38)**: Fixed residual calculations, per-angle $\chi^2$ decomposition, parameter scaling, and state synchronization across NLSQ strategies.
  - **`xpcsjax/data/` (12 confirmed bugs, #33, #35)**: Fixed an inert allocation guard on `.npz` cache reads (where `mmap_mode` rendered size checks ineffective), resolved a memory leak caused by a circular reference between `AdvancedMemoryManager` and `MemoryPressureMonitor`, and ensured background thread shutdown on exit.
  - **`xpcsjax/core/` (6 confirmed bugs, #34)**: Fixed edge-case numerical issues and parameter bound checks in model evaluators.
  - **Silent failure & code review sweep (13 confirmed bugs, #36, #39)**: Resolved silent exception swallowing, fallback bugs, and missing edge-case handling.
- **Silenced expected `RuntimeWarning`s in degenerate-input guard paths** when handling edge cases in statistical diagnostics and fitting guards.
- **CI / Mypy / CodeQL**: Fixed pre-existing mypy hard-gate failures and CodeQL security alerts (#352-#357, #359).
- **CMA-ES escape no longer reports `converged`/`good` on a refinement-only
  success** (#25). The `two_component` joint CMA-ES escape's "cmaes"
  kept-branch left its success flag at the default, so `solve_success` fell
  back to `global_escape is not None` — always `True` once the CMA-ES vector
  beat the warm start, even when the global search itself exhausted its
  restart budget (`reason=max_restarts`) and only a post-search NLSQ polish
  produced the improvement. This let a degenerate, physically-collapsed
  result print `status=converged`/`quality=good` with all-NaN
  uncertainties — observed on a real C045 `two_component` fit. The real
  `nlsq` backend's convergence-reason vocabulary (`"xtol"` only — the
  previous `CMAES_CONVERGED_REASONS` constant was pycma-era dead code that
  never matched anything) now gates the success flag.
- **Heterodyne multistart candidates were silently re-solving the same
  starting point** (#24). `heterodyne_multistart`'s worker only called
  `update_values()`, which never moves the frozen initial-values snapshot
  `fit_nlsq_multi_phi` actually reads from — so every LHS-sampled candidate,
  and the final best-start re-fit, started from the same config values,
  defeating multistart entirely. Added
  `ParameterManager.reseed_initial_values()` to move both the live values
  and the frozen snapshot together.
- **`adjust_covariance_for_transforms` call-site arg mismatch** (#22). The
  sequential per-angle result-assembly path in `wrapper.py` passed 4
  positional args to a 3-param function (an unused solver-space params
  array leaked in), which would raise `TypeError` on any `laminar_flow`
  sequential-per-angle fit with an active shear-parameter transform.
  Caught by mypy; no prior test exercised the branch, now covered.
- **Redundant `JAX_PLATFORMS` warning silenced** (#23). `device.cpu` warned
  unconditionally whenever the JAX backend was already live, even though
  xpcsjax's own `__init__.py` pre-sets `JAX_PLATFORMS=cpu` before any JAX
  import — the common case. Now only warns when the live backend actually
  diverges from `cpu`.
- **Heterodyne per-angle `contrast`/`offset` bounds override was silently
  ignored.** The `individual`/`averaged`/`constant` scaling-first bounds
  builders in `heterodyne_core.py`, `heterodyne_engine_route.py`, and
  `heterodyne_constant_mode.py` pulled `contrast`/`offset` bounds from the
  static `ParameterRegistry` defaults (`[0,1]`/[0.5,1.5]`) instead of the
  config-resolved `ParameterManager`, so a tightened
  `parameter_space.bounds` override for `contrast`/`offset` had no effect on
  the NLSQ solve even though physics params respected it correctly.
- **GUI design-critique findings addressed** (#11). Cancel now asks for
  confirmation and gets its own toolbar separator from Run (previously one
  misclick discarded a possibly multi-minute fit with no undo); every
  toolbar/File-menu action gained a keyboard shortcut and tooltip; Edit
  Config validates YAML syntax before writing instead of silently saving
  invalid YAML; the Comparison dock renders a real side-by-side table with a
  `≠` marker on disagreeing rows; the per-phi results grid gained a
  color-bar legend (values were previously auto-scaled per tile with no
  legend, so identical colors could mean different numbers on different
  tiles) and a "Jump to φ" navigator above 8 angles; log lines and the
  FIT FAILED header are now severity color-coded; a persistent status-bar
  label now names which dataset Run targets; and the previously-orphaned
  HDF5/C₂ inspector (`data_inspect.py`) is now reachable via a new
  "Inspect Data File…" File-menu action. Follow-up bugfixes from the same PR:
  `ComparisonView` no longer crashes on a `None` chi-squared value, the
  color-bar's colormap resolution is now guarded the same way the sibling
  plot-colormap call already was, and `DataInspectDialog` catches the wider
  `RuntimeError`/`KeyError`/`ValueError` surface a corrupted-but-valid HDF5
  file can raise (previously only `OSError` was caught).
- **PyInstaller spec was missing Pillow.** `pillow>=12.3.0` (matplotlib's
  transitive image-backend dependency) was absent from both
  `xpcsjax-gui.spec`'s `collect_all()` list and the freeze-safety test's
  covered-dependency allowlist, failing
  `test_pyinstaller_spec_covers_runtime_deps` on every push. Added a real
  `collect_all("PIL")` entry (Pillow ships a compiled extension and
  dynamically-loaded format plugins that static analysis misses) plus the
  `pillow` → `PIL` dist/import-name alias.
- **Whole-codebase debug audits: 168 confirmed bugs across all 12 modules**,
  fixed module-by-module via a discover → adversarially-verify workflow,
  each round closed with a 4-agent adversarial re-review of the fix diff
  itself (145 bugs, reconciled with the concurrent docs PR #18; then a
  further 23 confirmed across `cli`/`config`/`data`/`device`/`gui`/`io`/
  `optimization`/`runtime`/`service`/`utils`/`viz`). Representative fixes:
  per-angle plot filename collisions when two phi angles round to the same
  integer; inverted (empty) `parameter_space.bounds` YAML silently accepted
  instead of rejected; unlocked deque iteration racing a background memory
  monitor thread; integer-dtype `c2_exp` silently truncating the
  negative-correlation repair floor; OS-core-reservation math zeroing out at
  exact 16/32-core boundaries; malformed numeric YAML config values accepted
  without clear errors; `REQUIRED_DEPENDENCIES`/`PUBLIC_API_SYMBOLS` drift
  from `pyproject.toml`/`__all__`; `logging.configure()` crash when all
  level args are `None`. All prior audits' verified non-defects
  (heterodyne `final_cost` path-dependence, shear double-radians port,
  Gap A/L5 design choices, C044 degeneracy, pointwise-evaluator
  non-wiring, etc.) were re-confirmed correct and left untouched.

### Security

- **Bumped `cryptography` dependency to `50.0.0`** to resolve CVE-2026-69247.

### Documentation

- Added pre-release software disclaimer banner to `README.md`.
- Documented heterodyne `tied_parameters` configuration in user guide and theory docs (#30).
- Documented `XPCSDataLoader` context-manager usage (#40).
- Added `make test-viz` target to developer commands reference (#41).
- Added missing API pages for the `device`/`io`/`utils` modules — the
  `api/index.rst` toctree only covered 9 of the 12 top-level packages (#18).
  Added `tests/test_docs_structure.py`, a structural doc-coverage check
  requiring every top-level `xpcsjax` submodule to have a
  `docs/source/api/{name}.rst` page (page-existence only, not per-symbol
  coverage — see `docs/adr/0001-automated-structural-doc-coverage-check.md`).

### Testing / Internal

- **Graphify dead-code cleanup**: Removed 17 unused/dead-code symbols identified via graphify knowledge graph audit (#32).
- Consolidated `_decompose_chi2_per_angle` import path (#28).
- Closed test-coverage gaps flagged by the debug-audit reviews: `cmaes_sigma0`
  value-level checks at both joint-escape sites, the `_fit_cmaes` DOF clamp
  preventing negative `reduced_chi_squared` on tiny matrices, per-angle
  `phi_index` threading in `postfit.py`, `nlsq_plots.py` null-config-section
  guards, and the heterodyne streaming path's own `auto_tune_lambda` call
  site (#17, #21).
- CI: fixed Windows-only failures unrelated to the above code changes — bare
  `bash` on `windows-latest` now resolves to the WSL launcher stub instead of
  Git-for-Windows' `bash.exe` (added explicit resolution), and a `Path.stat`
  test monkeypatch was broadened/scoped to tolerate `follow_symlinks=` and
  avoid masking `get_safe_output_dir`'s unrelated `exists()` call.
- `.gitignore` cleanup and lockfile update (`uv.lock`).
- Hardened the PyInstaller spec's `collect_all()` drift-guard extraction
  against comment text — a `):`-shaped sequence or a quoted word inside any
  spec comment could corrupt the regex-extracted dependency list; extraction
  now strips comments first via a shared `_extract_collect_all_names()`
  helper.
- Added a repo-level write-time Python quality gate (#7).
- Bumped GitHub Actions to their Node 24 majors (`checkout` v5,
  `setup-python` v6, `upload/download-artifact` v5).

## [0.1.1] - 2026-06-26

Maintenance release. No user-facing behavioural or API changes; the fitting
results, public API, and config formats are identical to 0.1.0.

### Changed

- **System memory detection unified and simplified** in the optimization
  memory-strategy layer — a single detection path replaces the previous
  duplicated logic. Behaviour-preserving.
- Removed obsolete adapter metadata methods that were no longer referenced by
  any live path.

### Internal / CI

- Mirror pushes to the OSTI GitLab instance (`wchen/xpcsjax`) via a new
  `.github/workflows/mirror.yml`.
- Repinned `pypa/gh-action-pypi-publish` to a valid `v1.14.0` commit SHA in the
  release workflow.
- Rebuilt the graphify codebase knowledge graph and refreshed the README
  badges.

## [0.1.0] - 2026-06-22

### Added

- Initial consolidated release. xpcsjax v0.1 ports the homodyne and
  heterodyne NLSQ pipelines into a single JAX-native package.
- **Unified public API** — seven lazy-loaded symbols:
  `xpcsjax.data.xpcs_loader.load_xpcs_data`,
  `xpcsjax.optimization.nlsq.fit_nlsq`,
  `xpcsjax.config.ConfigManager`,
  `xpcsjax.core.HomodyneModel`,
  `xpcsjax.core.HeterodyneModel`,
  `xpcsjax.optimization.nlsq.results.OptimizationResult`,
  `xpcsjax.viz.nlsq_plots.generate_nlsq_plots`.
- **JAX-first with float64.** `JAX_ENABLE_X64=1` is set at package
  import time; parameters span 6+ orders of magnitude and float32 is
  unsafe.
- **Homodyne parity oracle.** Characterisation tests pin xpcsjax's
  homodyne output to upstream `homodyne` results at `rtol=1e-10`.
- **Heterodyne multi-angle.** Joint fitting across φ angles with
  χ²-exact residuals using the per-angle scaling layouts `constant` /
  `individual` / `auto` (`auto` resolves to `averaged` at `n_phi ≥ 3`,
  else `individual`); returns a single `OptimizationResult`.
- **NLSQ engine split.** xpcsjax owns strategy routing, the 5-layer
  anti-degeneracy controller, CMA-ES escape, LHS multistart,
  angle-stratified chunking, and shear weighting. NLSQ owns the
  `CurveFit` JIT cache and the trust-region solve.
- **Anti-degeneracy controller** with five composable layers: per-angle
  reparameterisation, hierarchical optimisation, adaptive
  cross-validation regularisation, gradient-collapse monitoring, and
  shear-sensitivity weighting.
- **Memory-aware strategy selection** via
  `xpcsjax.optimization.nlsq.select_nlsq_strategy` — picks between
  in-memory, hybrid-streaming, and out-of-core paths based on dataset
  size and available RAM. (Angle-stratified least squares is a separate
  ≥1M-point dispatch path.)
- **Visualization module** (`xpcsjax.viz`) — three public plot
  functions (`plot_nlsq_fit` 3-panel comparison, `plot_residual_map`
  4-panel diagnostic, `plot_simulated_data` single-panel theoretical
  heatmap), orchestrated by `generate_nlsq_plots`. Artifacts are
  serialised as LZMA-compressed NPZ + JSON under
  `output_dir/simulated_data/`. Optional Datashader fast path (5–10×
  per-call speedup; install via `pip install 'xpcsjax[viz-fast]'`)
  with transparent matplotlib fallback. Parallel multi-process
  rendering via `multiprocessing.Pool(spawn)`.
  `xpcsjax.viz.diagnostics.compute_diagonal_overlay_stats` extracts
  the t₁ = t₂ diagonal from experimental and fitted c² surfaces.
- **Desktop analysis workbench (GUI)** (`xpcsjax/gui/`). A PySide6 graphical
  front-end registered as the `xpcsjax-gui` / `xj-gui` console script
  (`xpcsjax.gui.app:main`; recognises `--help` / `--version`, forwards the rest
  to Qt). Config-first, toolbar-driven workflow (Create Config → Edit Config →
  Load Config → Run → Cancel → Export Figure, no tabs), an Inspector dock
  (params / uncertainties / diagnostics), a streaming Fitting-Process log
  dock, interactive PyQtGraph per-phi result/residual plots, and a
  datasets→runs project sidebar with side-by-side comparison. Sessions persist
  to `.xpcsproj` JSON (atomic writes, per-run output dirs).
  **Architectural invariant:** the GUI process never imports JAX — every fit
  runs in a separate `spawn` worker (`xpcsjax/gui/ipc/`) that lazily imports
  JAX + the service layer and streams structured `FitEvent`s back to the UI.
  Optional install: `pip install -e ".[gui]"`. PyInstaller freeze support via
  `.[packaging]` + `packaging/xpcsjax-gui.spec` (one-dir bundle,
  `multiprocessing.freeze_support()` first). Documentation:
  `docs/source/user_guide/gui.rst`.
- **Headless core-service layer** (`xpcsjax/service/`). The argparse-free,
  Qt-free orchestration seam shared by the CLI and the GUI worker:
  `service.config` (JAX-free `load_config` / `validate_config` / `available_modes`
  / `template_dict`), `service.events` (JAX-free streamed `FitEvent` schema),
  and the worker-side `service.data` / `service.fit` / `service.plots`, plus
  `service.persist` (result serialisation, relocated from `cli.result_saving`).
  Documentation: `docs/source/api/service.rst`.
- **Command-line interface** (`xpcsjax/cli/`). Console scripts registered in
  `pyproject.toml`, each with an `xj` short alias:
    - `xpcsjax` / `xj` — single flat flag-driven command for NLSQ fits;
      `--plot-experimental-data` / `--plot-simulated-data` switch to a
      standalone-plot path that skips optimisation.
    - `xpcsjax-config` / `xj-config` — generate, `--show-template`,
      `--validate`, or `--interactive`ly build a YAML config from the four
      mode templates.
    - `xpcsjax-config-xla` / `xj-config-xla` — inspect/print the CPU
      `XLA_FLAGS`.
    - `xpcsjax-validate` / `xj-validate` — validate the installation.
    - `xpcsjax-post-install` / `xpcsjax-cleanup` (+ `xj-` aliases) — install
      and remove shell completion + XLA activation scripts.
    - `xjexp` / `xjsim` — plotting shortcuts (experimental QC / simulated C₂),
      mirroring upstream heterodyne's `hexp` / `hsim`.
- **Runtime utilities** (`xpcsjax/runtime/`). System validator
  (`xpcsjax.runtime.utils.system_validator`) checking environment, dependency
  versions, JAX/float64 config, and template / public-API integrity
  (NLSQ-only — no Bayesian/MCMC probes), plus the bash/zsh/fish completion and
  XLA activation shell assets under `xpcsjax.runtime.shell`.
- Documentation: `docs/source/user_guide/cli.rst`, `docs/source/api/cli.rst`,
  and `docs/source/api/runtime.rst`.
- **Heterodyne joint global escapes (parity gap C closed).** The joint
  CMA-ES (`enable_cmaes=True`) and joint multistart (`multistart=True`)
  escapes in `heterodyne_core.py` are now real global escapes over the full
  `[physics | scaling]` vector — seed-pinned, keep-better vs. the plain NLSQ
  joint fit, and best-effort fall back on failure (reusing the shared
  `fit_with_cmaes` / `run_multistart_nlsq`). Escape results are tagged
  `nlsq_diagnostics["global_escape"]` and carry NaN covariance /
  uncertainties with `n_iterations=0` by construction. See
  `docs/source/theory/heterodyne_anti_degeneracy.rst`.
- **Dedicated heterodyne logging module**
  (`optimization/nlsq/heterodyne_logging.py`). The `two_component` core and
  stratified-LS paths now route progress/banner logging through it for
  structured-logging parity with the `laminar_flow` pipeline (resolves the
  multi-minute stratified-LS silence).

### Changed

- **Heterodyne streaming anti-degeneracy (parity gap D closed).** The
  `two_component` STREAMING tier no longer freezes the quantile-estimated
  per-angle scaling. It now optimizes the scaling tail (contrast + offset)
  and runs L1–L4, reaching mechanism parity with `laminar_flow` streaming.
  The scaling treatment is selected by `anti_degeneracy_config.per_angle_mode`,
  with `"auto"` as the default — including when `anti_degeneracy_config` is
  absent/`None` (no "freeze when unconfigured" special case). `"auto"`
  resolves to `auto_averaged` at `n_phi ≥ constant_scaling_threshold`
  (default 3), else `individual`; `per_angle_mode="constant"` is the explicit
  frozen-scaling opt-out. See
  `docs/source/theory/heterodyne_memory_strategy.rst`.
- **Symmetric anti-degeneracy diagnostics.** Both `laminar_flow` and
  `two_component` now emit the same top-level `nlsq_diagnostics` activation
  keys (`hierarchical_active`, `regularization_active`, `shear_weighting`,
  plus `gradient_monitor` when L4 ran) via the shared
  `assemble_anti_degeneracy_diagnostics` across every dataset-size path.
  `shear_weighting` is reported inactive for heterodyne by design (L5 is
  `laminar_flow`-only).

- **Deprecation — `analysis_mode` taxonomy.** The bare value
  `analysis_mode: static` is deprecated. It was ambiguous between
  `static_isotropic` (angle-collapsed) and `static_anisotropic`
  (angle-resolved) and silently collapsed downstream. The canonical set
  is now exactly four modes:
    - `static_isotropic`
    - `static_anisotropic`
    - `laminar_flow`
    - `two_component` (with `heterodyne` accepted as a case-insensitive
      synonym, normalised to `two_component` at config load time)

  `ConfigManager._normalize_analysis_mode` still accepts the legacy bare
  value but rewrites it to `static_anisotropic` (the drop-in replacement
  that preserves angle resolution) and emits a deprecation warning at
  config-load time. Migrate old configs to one of the canonical modes to
  silence the warning.

  See `docs/source/user_guide/analysis_modes.rst` for the full mode
  reference.

### Removed

- **Per-angle-mode unification (Phase 7) — the `fourier` per-angle scaling
  mode is gone.** Both `laminar_flow` and `two_component` now expose a single
  canonical vocabulary of three per-angle scaling layouts — `constant`,
  `averaged`, and `individual` (resolved from the `auto` default) — across all
  eight execution paths. The Fourier-reparameterized scaling tail and its
  `independent` sibling were deleted along with the
  `optimization/nlsq/fourier_reparam.py` module, the `FourierReparameterizer`
  class, the `fourier_order` / `fourier_auto_threshold` config keys (all four
  mode templates plus the homodyne and heterodyne config dataclasses), and the
  `fourier_basis_dim` diagnostics key. **Breaking:** configs that set
  `per_angle_mode: fourier` (or `independent`) are rejected at resolve time —
  use `individual` for free per-angle scaling or `averaged` for the
  angularly-averaged two-DOF tail. Verified no-worse-SSR on the laminar
  CMA-ES / stratified / streaming paths; the homodyne `rtol=1e-10` parity
  baselines were regenerated against explicit `individual`.
- **Dead-code cleanup** — removed code that was unreachable, superseded, or
  never wired into the NLSQ pipeline. No behavioural change; verified by the
  full suite (1253 passed, 8 skipped).
    - `xpcsjax/core/theory.py` — the unused `TheoryEngine` module, ported
      verbatim from homodyne but never imported by any live path.
    - Deprecated streaming shims in
      `optimization/nlsq/strategies/hybrid_streaming.py`
      (`fit_with_streaming_optimizer_deprecated`,
      `fit_with_streaming_optimizer_stratified_deprecated`) together with their
      only (also dead) caller `NLSQWrapper._fit_with_streaming_optimizer`.
    - `StratifiedResidualFunction._compute_chunk_residuals_raw` — raised
      `RuntimeError` on call; the live path is `_call_jax_vectorized`.
    - The duplicate `compute_g2_scaled_with_factors` in
      `core/physics_nlsq.py` (the live copy lives in `core/jax_backend.py`).
    - Unused symbols `NLSQCheckpointError`, `FallbackInfo`,
      `cli/xla_config.auto_configure`,
      `heterodyne_parameter_names.get_param_index`, and the module-level
      `heterodyne_parameter_space.clamp_to_open_interval`.
    - The dangling `xpcsjax.core.theory` Sphinx autodoc stub in
      `docs/source/api/modules.rst`.

### Fixed

- Removed dangling Sphinx autodoc reference to
  `xpcsjax.config.parameter_space.PriorDistribution` (the class was
  deleted during the Phase-7 CMC cleanup but the autodoc directive
  survived, producing a build warning).
- **Per-angle heterodyne CMA-ES escape now honours its config.** `_fit_cmaes`
  previously dropped `seed` (non-reproducible), `cmaes_warmstart_auto_skip` /
  `*_skip_threshold` (paid for a full global search even when the NLSQ
  warm-start was already good), and `cmaes_sigma0` (always used step `0.5`).
  Each angle is now seed-pinned (`_PER_ANGLE_CMAES_SEED + angle_idx`), skips
  below threshold, and threads `sigma0` through — and tags
  `metadata["global_escape"]` for diagnostics-contract symmetry with the
  joint escapes.
- **Heterodyne joint global escapes honour the resolved per-angle scaling
  mode** instead of forcing Fourier — `effective_mode` is resolved before the
  global-escape gate, so enabling CMA-ES / multistart never changes the
  scaling layout (`auto → averaged` at `n_phi ≥ 3`, else `individual`).
- **Flow-parameter units corrected** in `ParameterRegistry`: `gamma_dot` and
  `v_offset` were labelled `nm/frame`; the physically correct unit is `Å/s`
  (metadata-only — bounds, defaults, and log-space flags unchanged).
- **Noise-normalized stratified-LS reduced χ².**
  `build_hybrid_streaming_result` now computes `SSR / (σ²_noise · dof)` (the
  driver threads an estimated far-lag photon-noise variance via
  `info["sigma2_noise"]`) instead of raw `SSR/dof`, which collapsed to
  ~0.0024 on normalized C₂ data and mislabelled fits as "good".
- **Heterodyne visualization reads physics-first parameters.** Heterodyne
  `result.parameters` is laid out `[physics | contrast | offset]` (vs.
  homodyne's scaling-first layout); the viz unpackers and uncertainty
  slicing now use the heterodyne layout, fixing a C044 fitted-C₂ heatmap that
  rendered ~1e6.
- **Robustness guards** against non-finite values and a JIT-cache thread race
  on the heterodyne paths.

### Documentation

- Added `make docs` target that runs Sphinx with `-W` (warnings treated
  as errors), so dangling autodoc references and broken cross-refs fail
  the build instead of accumulating silently. Wired into `make ci-full`.
- Reconciled the `api/modules.rst` "All modules" page with the live package:
  removed the deleted `xpcsjax.core.heterodyne_physics`, registered the
  modules added since (CLI, runtime, viz, and the new heterodyne NLSQ
  modules), and fixed stale `:mod:`/`:func:`/`:class:` cross-references in the
  user-guide and theory pages so the strict `-W` build is warning-clean.

### Out of scope (v0.x series)

- Bayesian sampling — NumPyro, BlackJAX, NUTS, HMC, CMC (Consensus
  Monte Carlo), ArviZ, parallel tempering. Use the upstream `homodyne`
  / `heterodyne` packages for Bayesian XPCS analysis.
- GPU support. v0.1 sets `NLSQ_SKIP_GPU_CHECK=1` and runs CPU-only;
  GPU paths are planned for v0.2+.

[Unreleased]: https://github.com/imewei/xpcsjax/compare/v0.1.11...HEAD
[0.1.11]: https://github.com/imewei/xpcsjax/compare/v0.1.10...v0.1.11
[0.1.10]: https://github.com/imewei/xpcsjax/compare/v0.1.9...v0.1.10
[0.1.9]: https://github.com/imewei/xpcsjax/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/imewei/xpcsjax/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/imewei/xpcsjax/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/imewei/xpcsjax/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/imewei/xpcsjax/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/imewei/xpcsjax/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/imewei/xpcsjax/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/imewei/xpcsjax/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/imewei/xpcsjax/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/imewei/xpcsjax/releases/tag/v0.1.0
