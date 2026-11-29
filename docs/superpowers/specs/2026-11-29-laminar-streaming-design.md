# laminar_flow streaming (issue #88)

Status: awaiting approval. Four questions are open (see "Open questions").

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
- Out, behaving as today: `individual` mode, per-angle scaling switched off, the
  static modes, the layer 2 (hierarchical) branch, `two_component`, and NLSQ.

The out-of-scope paths keep today's flat `sigma` gather. The hierarchical branch
weights its loss with it; the others pass it to NLSQ, which refuses it, so they
fall back and record the same reason as now.

`individual` reaches this branch only when the user switches layer 2 off (and,
above 3 angles, layer 5 as well). Leaving it out avoids a second starting rule
and the layer 3 group-variance term, which changes the objective there. In
`averaged` and `constant` modes that term is zero or off unless the config sets
its own `group_variance_indices`.

## Approaches

| | Approach | Trade-off |
|---|---|---|
| A (chosen) | Keep NLSQ streaming; fix its inputs and check its output | Small change; weak-shear fits may not converge |
| B | Replace it with the chunked out-of-core solver | One solver, but it needs better convergence and layer 5 |
| C (dropped) | Skip the warmup | Overrides NLSQ internals; reports `converged` at parameter bounds |

## Design

1. **Observed rows.** A row is fitted if it is off the diagonal and its `sigma`
   is above `1e-10`; the others are dropped before the solver, as
   `two_component` streaming does. Start, solver, cost and covariance all use
   these rows. If none is left, raise. The public entry point already refuses
   zero and non-finite `sigma`.
2. **`sigma`.** Divide data and model by it and pass NLSQ none. The model looks
   up `1/sigma` in the `(n_phi, n_t, n_t)` grid, put into sorted-angle order
   once, with the three indices it already receives, so the input stays three
   columns. Data is divided chunk by chunk, and no flat `sigma` array is built.
3. **Starting contrast and offset** (`averaged` only; `constant` keeps its frozen
   quantile values). Solve one pair by weighted linear least squares of the data
   on `(g1², 1)` at the starting physics and clip it to bounds. Keep it only if
   its weighted cost is below that of the current start (the mean of the
   per-angle quantile estimates); keep the current start if the two columns are
   dependent. This replaces the documented averaged start, so the layer 1 text,
   log banner and diagnostics `method` change with it.
4. **Cost guard.** Fall back to stratified least squares, recording the reason,
   if the result has a non-finite parameter or cost, or if its weighted data cost
   exceeds the start's by more than a factor `1 + 1e-9`.
5. **Covariance.** Replace NLSQ's, which counts input rows and returns no normal
   matrix. One extra pass builds `R` by chunked QR of the weighted data Jacobian,
   taken in the parameter vector the solver receives. The new matrix replaces
   `result["pcov"]` before the existing finalize, fixed-restore and expansion
   steps.
   Report unknown (`covariance_is_placeholder`) if the Jacobian or cost is
   non-finite, if rows do not exceed the effective parameter count, or if `R` is
   rank-deficient. Otherwise use `s² (RᵀR)⁻¹`, with `s²` the weighted cost over
   rows minus effective parameters, as the stratified path does. The finiteness
   and row checks come first because `rank_deficient_covariance` also returns
   `None` for unusable input. Fixed parameters keep zero uncertainty.
6. **Diagnostics.** Layer 5 reports how many weighted warmup steps ran and that
   the weights also decide whether NLSQ skips the warmup. Layer 4: question 4.

The new passes (start, costs, covariance) accumulate chunk by chunk.

## Open questions

### 1. Shear weighting (layer 5)

The approved approach said to apply layer 5 in both solver phases. That cannot
hold together with "matches stratified least squares", because the stratified
solve applies no shear weighting.

| Option | Effect |
|---|---|
| 1 (proposed) Warmup only, as today; diagnostics say so | Final results matched stratified where measured |
| 2 Not at all on this branch; diagnostics say inactive | Final solve is the same as in option 1 |
| 3 Both phases (approved earlier) | A different objective from the full-batch fit; one run turns `failed`; needs a new covariance formula |

- `anti_degeneracy.rst:427-430` says layer 2 is mandatory for layer 5. This
  branch runs without layer 2.
- NLSQ skips the warmup when the weighted loss is below 1% of the variance of the
  data it is given. After division by an uneven `sigma` that variance is mostly
  the spread of `1/sigma`, so the warmup was skipped even from a poor start. In
  option 1 the weights then take no step.
- In the measurements, weighted warmup steps ran only from the poor start with
  uniform `sigma` (200 steps, matched stratified).

| 5-angle case | Stratified | Warmup only | Both phases |
|---|---|---|---|
| `none` | 188.257 | not measured | 188.589, `failed` |
| `doff,dt,offphi`, poor start | 186.532 | 186.532 | 186.591 |
| `doff,dt,offphi`, uneven `sigma` | 183.920 | 183.920 (warmup skipped) | 183.980 (warmup skipped) |

Chi-squared has no shear weights. In the second row `D0` is 7994.4 for
stratified and 7989.7 for both phases.

### 2. Status when shear is weakly determined

Gauss-Newton can end at its iteration limit at a slightly higher chi-squared
than stratified (first three rows of the evidence table). Today the user gets
`converged` from the fallback. The cost guard does not catch this.

| Option | Effect |
|---|---|
| A `failed` (approved earlier) | What the code yields as it stands: the streaming `info` carries no solver status |
| B (proposed) `max_iter` | What the fitting guide defines for an iteration limit; pass the status through for that stop only, never for a failed phase |
| C Fall back to stratified | Same status as today; needs the in-memory solve and its memory |

### 3. One existing test must change

`test_laminar_sigma_fit_reports_its_stratified_fallback`
(`tests/optimization/test_streaming_sigma.py`) asserts the refusal this change
removes. Proposal: replace it with a streaming-success test, and keep its
fallback-reason assertions in a test that forces the fallback.

### 4. Layer 4 monitor

This branch builds the monitor, never passes it to the optimizer, and still
reports it in the diagnostics. Proposal: pass it as `callback=`, as
`two_component` streaming does (observational only). Alternative: stop reporting
it here.

## What "matches stratified" means (proposed)

Same data through the public entry point, default config (so no
`execute_layers`).

- `averaged`: chi-squared within `1e-8` relative, each parameter within 0.01
  stratified standard errors, uncertainties within 1%, fixed parameters exact.
- `constant`: chi-squared no higher than stratified's by more than `1e-8`
  relative. Equality is not required: see the table below.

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
still falls back to the hungrier stratified solver, as today.

## Evidence for the inputs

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

The warmup was skipped in both "uneven and poor start" runs; the 5-angle one kept
layer 5 weights on it. Where both solvers converged, chi-squared agreed to better
than `1e-9` relative and NLSQ's uncertainties to the 3 digits compared.

## Tests (written first)

- Through the public entry point: a poor start, and uneven positive `sigma` with
  unsorted angles, each stream without fallback and match stratified.
- `constant` mode streams without fallback and is no worse than stratified.
- Rows with `sigma` at or below `1e-10` do not enter the fit or its covariance.
- A non-finite or costlier result falls back with the reason; a cost equal within
  the tolerance does not.
- Dependent parameters (`beta` fixed at 0), non-finite input and too few rows
  give unknown uncertainties.
- A dependent or costlier scaling solve keeps the current start.
- `individual` mode and a static mode still fall back as today.
- Layer 5 and layer 4 diagnostics report what ran.
- The weak-shear status follows question 2.

Changing any other existing test needs a separate approval.

## Documentation

Update `theory/anti_degeneracy.rst` (the averaged start, lines 104-107, and
streaming rows in the path coverage table), the fitting guide's status text if
question 2 changes it, and the changelog.

Existing mismatches, not fixed here: `advanced/memory_routing.rst:34-37` says
streaming never builds an index array; the recommended-configuration table in
`theory/anti_degeneracy.rst` lists layer 3 off for `laminar_flow` while the
template enables it.

## Limits

- The cost guard misses a wrong minimum that still beats a poor start.
- With uneven `sigma` the warmup was skipped even from a poor start, so
  convergence there rests on Gauss-Newton and the cost guard.
- Reduced chi-squared counts excluded rows on both laminar routes; unchanged so
  that the routes agree.
- Not tested: the new covariance estimator, a dataset that exceeds memory, real
  data, non-finite `sigma` from a direct caller, weak shear from a poor start.

## Left to the builder

Names, and whether the new helpers move to their own module under `strategies/`.
