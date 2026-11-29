# laminar_flow streaming (issue #88)

Status: awaiting approval. Two decisions are open (shear weighting, weak shear).

## Why

Large `laminar_flow` fits routed to the streaming tier never stream. NLSQ 0.8.1
refuses `sigma`, `laminar_flow` always passes one, and the fit falls back to
in-memory stratified least squares, so the tier saves no memory. Removing
`sigma` alone exposes a worse failure: from a poor contrast/offset guess, one
run reported success at a chi-squared of 11,992,662 against 111.0.

So today's results are correct. This change must not trade them for wrong ones.

## Scope

- In: the plain (non-hierarchical) streaming branch, `laminar_flow` only.
- Out: the layer 2 (hierarchical) branch, the static modes (they keep today's
  fallback), `two_component`, and any change to NLSQ.

## Approaches

| | Approach | Trade-off |
|---|---|---|
| A (chosen) | Keep NLSQ streaming; fix its inputs and check its output | Small change; weak-shear fits end `failed` |
| B | Replace it with the chunked out-of-core solver | One solver, but it needs better convergence and layer 5 |
| C (dropped) | Skip the warmup | Overrides NLSQ internals; reports `converged` at parameter bounds |

## Design

1. **Starting contrast and offset.** Solve them by weighted linear least squares
   of the data on `(g1², 1)` at the starting physics: one pair in averaged mode,
   one per angle in individual mode, none in constant mode (frozen). Clip to
   bounds. Keep the quantile estimate if the two columns are dependent.
2. **`sigma`.** Divide data and model by it and pass NLSQ none. The model looks
   up `1/sigma` in the `(n_phi, n_t, n_t)` grid with the three indices it already
   receives, as the stratified path does, so the input stays three `int32`
   columns. The grid is put into sorted-angle order once. A point whose `sigma`
   is non-finite or at most `1e-10` gets zero weight, as in the stratified path.
3. **Cost guard.** If the weighted cost at the result exceeds the cost at the
   start, raise `RuntimeError`. The existing handler then runs stratified least
   squares and records the reason.
4. **Rank check.** NLSQ returns no normal matrix, so make one extra pass over the
   data: chunked QR of the weighted Jacobian, then the existing
   `covariance.rank_deficient_covariance`. A rank-deficient fit reports unknown
   uncertainties (`covariance_is_placeholder`).
5. **Shear weighting (layer 5).** See the first open decision.

The starting scaling, both cost values and the rank check are accumulated chunk
by chunk, never on all points at once.

## Open decision 1: shear weighting

The approved approach said to apply layer 5 in both solver phases. Measurement
shows that this cannot hold together with "matches stratified least squares",
because the stratified solve applies no shear weighting.

| Option | Effect |
|---|---|
| 1 (proposed) Warmup only, as today; diagnostics say so | Final results match stratified |
| 2 Not at all on this branch; diagnostics say inactive | Final results match stratified |
| 3 Both phases (approved earlier) | Results differ; one run turns `failed`; uncertainties need a new weighted formula |

Option 1 keeps today's use of the weights. The final Gauss-Newton solve is
unweighted, so they can only change the path to it. The diagnostics list the
phases that actually used them, which is none when NLSQ skips the warmup. Issue
#88 allows this ("or the diagnostics say it does not").

Measured chi-squared (unweighted by shear):

| 5-angle case | Stratified | Warmup only | Both phases |
|---|---|---|---|
| `none` | 188.257 | not measured | 188.589, `failed` |
| `doff,dt,offphi`, poor start | 186.532 | 186.532 | 186.591 |
| `doff,dt,offphi`, uneven `sigma` | 183.920 | 183.920 (warmup skipped) | 183.980 |

In the second row `D0` is 7994.4 for stratified and 7989.7 for both phases.

## Evidence for parts 1 and 2

A throwaway patch of the solver call, on 300-point synthetic data tiled 4000
times, layer 5 off in streaming. "Poor start" perturbs `D0`, `alpha`,
`gamma_dot_t0` and `beta`. Uneven `sigma` is random in 0.005 to 0.02 with about
5% zeros.

| Case | Angles | Stratified | Streaming |
|---|---|---|---|
| `none` | 3 | 111.720 | 111.794, `failed` |
| `doff` | 3 | 111.716 | 111.791, `failed` |
| `offphi` | 3 | 111.861 | 111.882, `failed` |
| `dt` | 3 | 111.006 | 111.006 |
| `dt`, poor start | 3 | 111.006 | 111.006 |
| `dt`, uneven `sigma` | 3 | 110.092 | 110.092 |
| `none` | 5 | 188.257 | 188.257 |
| `doff,dt,offphi` | 5 | 186.532 | 186.532 |
| `doff,dt,offphi`, poor start | 5 | 186.532 | 186.532 |
| `doff,dt,offphi`, uneven `sigma` | 5 | 183.920 | 183.920 |

Where both converge, chi-squared agrees to better than 1e-9 relative and the
uncertainties agree to the 3 digits compared. The `sigma` grid lookup of part 2
was checked on both uneven cases.

## Open decision 2: weak shear

For weakly determined shear (the first three rows), a user gets `converged`
from the stratified fallback today and would get `failed` at a slightly higher
chi-squared afterwards. The cost guard does not catch this.

| Option | Effect |
|---|---|
| 1 (proposed, as approved) Report the streaming result as `failed` | Keeps the memory relief; status gets worse than today |
| 2 Treat an unconverged result like the cost guard and fall back | Same status as today; these fits need the in-memory solve again |

## Tests (written first)

- A poor start streams, converges and matches stratified.
- Uneven `sigma` with zeros matches stratified.
- A result costlier than the start falls back, with the reason recorded.
- Dependent parameters (`beta` fixed at 0) give unknown uncertainties.
- Dependent scaling columns keep the quantile start.
- Layer 5 diagnostics name the phases that used the weights.
- A static mode still falls back as today.

The weak-shear test follows decision 2.

Changing an existing test needs a separate approval.

## Limits

- The cost guard misses a wrong minimum that still beats a poor start.
- Not tested: a dataset that exceeds memory, real data, individual mode on this
  branch, non-finite `sigma`, weak shear from a poor start.

## Left to the builder

Names, and whether the new helpers move to their own module under `strategies/`.
