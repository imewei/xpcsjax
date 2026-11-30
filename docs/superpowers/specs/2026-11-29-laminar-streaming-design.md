# laminar_flow streaming (issue #88)

Status: approved 2026-11-29. The four open questions are decided (see "Decisions").

## Why

Large `laminar_flow` fits routed to the streaming tier never stream. NLSQ 0.8.1
refuses `sigma`, `laminar_flow` always passes one, and the fit runs on in-memory
stratified least squares, recording the fallback. Removing `sigma` alone exposes
a worse failure: from a poor contrast/offset guess, one run reported success at a
chi-squared of 11,992,662 against 111.0.

This change must not trade the fallback's correct results for wrong ones.

## Scope

- In: the plain (non-hierarchical) streaming branch, `laminar_flow`, per-angle
  modes `averaged` (what `auto` resolves to for 3 or more angles) and `constant`.
- Out, behaving as today: `individual` mode, per-angle scaling switched off,
  a config that sets its own `group_variance_indices` while layer 3 is on, the
  static modes, the layer 2 (hierarchical) branch, `two_component`, and NLSQ.

The out-of-scope paths keep today's flat `sigma` gather. The hierarchical branch
weights its loss with it; the others pass it to NLSQ, which refuses it, so they
fall back and record the same reason as now.

`individual` reaches this branch only when the user switches layer 2 off (and,
above 3 angles, layer 5 as well). Leaving it out avoids a second starting rule
and the layer 3 group-variance term, which changes the objective there. In
`averaged` and `constant` modes that term is zero or off by default. Custom
groups can switch it on, and the stratified solve has no such term.

## Approaches

| | Approach | Trade-off |
|---|---|---|
| A (chosen) | Keep NLSQ streaming; fix its inputs and check its output | Small change; weak-shear fits may end `max_iter` |
| B | Replace it with the chunked out-of-core solver | One solver, but it needs better convergence and layer 5 |
| C (dropped) | Skip the warmup | Overrides NLSQ internals; reports `converged` at parameter bounds |

## Design

1. **Observed rows.** A row is fitted if it is off the diagonal and its `sigma`
   is above `1e-10`; the others are dropped before the solver, as
   `two_component` streaming does. Start, solver, cost and covariance all use
   these rows. If none is left, raise an error that the fallback handler does not
   catch, so neither solver runs on no data. The public entry point already
   refuses zero and non-finite `sigma`.
2. **`sigma`.** Divide data and model by it and pass NLSQ none. The model looks
   up `1/sigma` in the `(n_phi, n_t, n_t)` grid, put into sorted-angle order
   once, with the three indices it already receives, so the input stays three
   columns. Data is divided chunk by chunk, and no flat `sigma` array is built.
   With no `sigma`, every weight is one. A grid shared by all angles is broadcast
   to every angle. The reported chi-squared uses the same weights as the solve in
   both cases.
3. **Starting contrast and offset.**
   - `averaged`: solve one pair by weighted linear least squares of the data on
     `(g1², 1)` at the starting physics and clip it to bounds. Keep it only if
     its weighted cost is below that of the current start (the mean of the
     per-angle quantile estimates); keep the current start if the two columns are
     dependent. This replaces the documented averaged start, so the layer 1 text,
     log banner and diagnostics `method` change with it.
   - `constant`: the frozen quantile values, with the stratified path's bounds
     rule (minimum and maximum over angles; this branch takes the first angle's
     today). After a failed quantile estimate the optimized pair keeps the start
     the branch uses today.

   In both modes the quantile estimates and an optimized pair are bounded by the
   minimum and maximum over angles. The solver's vector is projected onto its
   bounds once; the expanded vector is not clipped again, so scaling stays tied
   or frozen and fixed values stay as configured.
4. **Cost guard.** Fall back to stratified least squares, recording the reason,
   if the result has a non-finite parameter (checked before the projection) or
   cost, or if its weighted data cost exceeds the start's by more than a factor
   `1 + 1e-9`.
5. **Covariance.** Replace NLSQ's, which counts input rows and returns no normal
   matrix. One extra pass builds `R` by chunked QR of the weighted data Jacobian,
   taken in the parameter vector the solver receives. The new matrix replaces
   `result["pcov"]` before the existing finalize, fixed-restore and expansion
   steps. Report unknown (`covariance_is_placeholder`) if the Jacobian or cost is
   non-finite, if rows do not exceed the effective parameter count, or if `R` is
   rank-deficient. Otherwise use `s² (RᵀR)⁻¹`, with `s²` the weighted cost over
   rows minus effective parameters, as the stratified path does. The finiteness
   and row checks come first because `rank_deficient_covariance` also returns
   `None` for unusable input. Fixed parameters keep zero uncertainty.
6. **Status**, set after the cost guard from NLSQ's top-level
   `convergence_reason`:
   - success: `converged`;
   - `Maximum iterations reached`: `max_iter`, set directly;
   - any other unsuccessful stop: `failed`.

   A `Phase failed` result gets no status: it raises with NLSQ's message and the
   fit falls back to stratified least squares (decided 2026-11-29). The raw status
   and reason go to the diagnostics. Raw status 0 must not reach the wrapper's
   regrading rule: NLSQ returns 0 for any stop it does not name, and the rule
   would turn such a `failed` into `max_iter`.
7. **Layer 5** is off on this branch: NLSQ residual weighting is disabled and the
   diagnostics carry the inactive marker. The layer 2 branch keeps it. Layer 3
   adds no penalty on this branch, so it is reported inactive.
8. **Layer 4.** When a scaling pair is optimized (`averaged`, or `constant` after
   a failed quantile estimate), pass the monitor as `callback=`. Its gradient is
   that of half the weighted cost over the observed rows, in the solver's reduced
   layout, summed chunk by chunk. At the default interval this adds a data pass
   per solver iteration. Fit with the monitor on and off must give identical
   parameters, cost and status; if it cannot, or only a full-size gradient is
   possible, report no monitor block instead. Frozen scaling has no ratio to
   watch: no callback, no block. With no observation, report
   `post_solve_fallback` only if the covariance condition was computed, and omit
   the block otherwise.

The new passes (start, costs, covariance) accumulate chunk by chunk.

## Decisions

The user asked for Codex's opinion to decide these. Codex picked; Claude checked
the cited code and documents.

| Question | Decision | Why |
|---|---|---|
| 1. Layer 5 | Off on this branch (replaces the earlier "both phases" and the proposed "warmup only") | `anti_degeneracy.rst:427-430` makes layer 2 mandatory for it; its weights also change NLSQ's warmup skip test; the full-batch solve has no shear weighting |
| 2. Iteration limit | `max_iter` (replaces the earlier `failed`) | The fitting guide's meaning of the status |
| 3. Refusal test | Replace it | It asserts the behaviour this change removes |
| 4. Layer 4 | Connect it, with a chunked gradient | The documents describe it as fed by the solver callback |

Issue #88 accepts diagnostics that say layer 5 does not apply. Earlier
measurements with both phases weighted ended at 186.591 against 186.532 for
stratified (`D0` 7989.7 against 7994.4).

## Existing tests that change

- `test_laminar_sigma_fit_reports_its_stratified_fallback`
  (`tests/optimization/test_streaming_sigma.py`) becomes two tests: streaming
  success (one solver call, no `sigma`, whitened data, no fallback), and a forced
  fallback that keeps the recovery action, fallback flag, exception type, reason,
  status and finite uncertainties. Decided (question 3).
- The shared fake `_CapturingOptimizer.fit`
  (`tests/optimization/_hybrid_streaming_fixtures.py`) gains a `callback`
  argument, with no assertion changed. Decision 4 needs it for
  `test_constant_mode_quantile_failure_resolves_l3_l4_as_averaged`. Approved
  2026-11-29.

## What "matches stratified" means

Same data through the public entry point, default config (so no
`execute_layers`).

- `averaged`: chi-squared within `1e-8` relative, each parameter within 0.01
  stratified standard errors, uncertainties within 1%, fixed parameters exact.
- `constant`: identical frozen contrast and offset and the same fitted rows; the
  weighted cost at one shared parameter vector agrees within `1e-8` relative; the
  streaming result is no higher than stratified's by more than `1e-8` relative.
  Equal minima are not required: see the table below.

| `constant` case | Angles | Stratified | Streaming |
|---|---|---|---|
| `dt` | 3 | 294,438.7, `converged` | 293,833.8, `converged` |
| `dt`, poor start | 3 | 293,917.2, `converged` | 293,833.8, `converged` |
| `doff,dt,offphi` | 5 | 182,591.5 | 182,591.5 |

On the 3-angle data stratified reports `converged` above the minimum streaming
finds from both starts. All six runs fit poorly, because the frozen quantile
scaling is far from the truth on this synthetic data.

## Memory

Peak resident memory of the whole process, one run each, with a throwaway patch
of the solver call:

| Rows | Stratified | Streaming | Reached before the solver |
|---|---|---|---|
| 1.2 million | 1.31 GB | 0.92 GB | not measured |
| 19.2 million | 10.66 GB | 6.48 GB | 5.32 GB |

Streaming lowers the peak, here to about 60%, but it still grows with the data:
NLSQ holds the whole input as `float64` and returns full residuals, and most of
the peak is reached before the solver call. The numbers include the probe's own
full-size copies, leave out the covariance pass, and use a 10 x 10 time grid, so
the `sigma` grid was tiny; a real one is as large as the data. A `MemoryError`
still falls back to the hungrier stratified solver: NLSQ returns one raised
inside a phase as `Phase failed`, which raises, and one raised elsewhere reaches
the fallback handler as today.

## Evidence for the inputs

The rows marked `failed` would now read `max_iter`.

300-point synthetic data repeated 4000 times, layer 5 off in streaming. "Poor
start" perturbs `D0`, `alpha`, `gamma_dot_t0` and `beta`. "Uneven" `sigma` is
random in 0.005 to 0.02 with about 5% zeros, injected past input validation.

| Case | Angles | Stratified | Streaming |
|---|---|---|---|
| `none` | 3 | 111.720 | 111.794, `failed` |
| `doff` | 3 | 111.716 | 111.791, `failed` |
| `offphi` | 3 | 111.861 | 111.882, `failed` |
| `dt` | 3 | 111.006 | 111.006 |
| `dt`, poor start | 3 | 111.006 | 111.006 |
| `dt`, uneven | 3 | 110.092 | 110.092 |
| `dt`, uneven and poor start | 3 | 110.092 | 110.092 |
| `none` | 5 | 188.257 | 188.257 |
| `doff,dt,offphi` | 5 | 186.532 | 186.532 |
| `doff,dt,offphi`, poor start | 5 | 186.532 | 186.532 |
| `doff,dt,offphi`, uneven | 5 | 183.920 | 183.920 |
| `doff,dt,offphi`, uneven and poor start | 5 | 183.920 | 183.920 |

The warmup was skipped in both "uneven and poor start" runs. Where both solvers converged, chi-squared agreed to better
than `1e-9` relative and NLSQ's uncertainties to the 3 digits compared.

## Tests (written first)

- Through the public entry point: a poor start, and uneven positive `sigma` with
  unsorted angles, each stream without fallback and match stratified.
- `constant` mode streams without fallback and meets the `constant` comparison,
  also with unequal per-angle scaling bounds.
- Rows with `sigma` at or below `1e-10` do not enter the fit or its covariance;
  with none left, the fit raises and no fallback runs.
- A non-finite or costlier result falls back with the reason; a cost equal within
  the tolerance does not.
- Dependent parameters (`beta` fixed at 0), non-finite input and too few rows
  give unknown uncertainties.
- A dependent or costlier scaling solve keeps the current start.
- Converged and iteration limit give their statuses; a failed phase falls back
  with the solver's message.
- `individual` mode, a static mode and custom group indices fall back as today.
- Layer 5 reports the inactive marker; layer 4 on and off give identical results
  and its block reports its observations.

Changing any other existing test needs a separate approval.

## Documentation

Update `theory/anti_degeneracy.rst` (the averaged start, lines 104-107, and
streaming rows in the path coverage table: layer 4 observational, layer 5 not
applied), the statement in `theory/heterodyne_memory_strategy.rst:191-214` that a
weighted `laminar_flow` streaming solve is always refused, and the changelog.

Existing mismatches, not fixed here: `advanced/memory_routing.rst:34-37` says
streaming never builds an index array; the recommended-configuration table in
`theory/anti_degeneracy.rst` lists layer 3 off for `laminar_flow` while the
template enables it.

## Limits

- The cost guard misses a wrong minimum that still beats a poor start.
- With uneven `sigma` the warmup was skipped even from a poor start, so
  convergence there rests on Gauss-Newton and the cost guard.
- Reduced chi-squared counts excluded rows on both laminar routes. Codex asked
  for the observed count; not adopted, because it changes numbers the stratified
  route reports today. Tracked in #93.
- Both stratified evaluators mis-gather a `sigma` shared by all angles
  (`(n_t, n_t)` or `(1, n_t, n_t)`) for every angle after the first: one synthetic
  vector gave chi-squared 59,347.7 with the slab and 50,724.7 with it broadcast.
  The streaming route broadcasts it, so the two routes disagree on such input.
  Not fixed here. xpcsjax fills a full grid when `sigma` is absent; a slab comes
  only from a caller.
- Data whose `t1` and `t2` axes differ, or hold distinct values within `1e-15`
  of each other, falls back to stratified, because this branch indexes both on
  the `t1` grid and drops equal indices.
- Not tested: the new covariance estimator, a dataset that exceeds memory, real
  data, non-finite `sigma` from a direct caller, weak shear from a poor start.

## Left to the builder

Names, and whether the new helpers move to their own module under `strategies/`.
