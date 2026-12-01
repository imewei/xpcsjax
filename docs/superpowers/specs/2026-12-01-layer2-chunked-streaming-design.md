# Layer-2 streaming in chunks (#98, then #104)

## Intent

A fit routed to streaming to bound memory must not evaluate the loss, gradient and Hessian on all data at once, and
must not report uncertainties for a nearly singular fit. The stratified streaming route must also refuse input whose
rows it would model at the wrong time.

The memory bound covers the solve and the covariance. It does not cover the final forward pass that builds the result
(`wrapper_stratified_route.py`, which evaluates the model on every row at once, as the #88 route also does), nor the
input data and residual vector, which stay in memory (decision 1).

## Not in scope

- A new optimizer or objective.
- Streaming the input data or the final residual vector from disk. Both stay in memory, as on the other streaming
  route.
- `two_component`, until #104.
- Checking time axes at every fit entry, and the row handling of out-of-core, stratified least squares and the other
  routes. These are existing faults, moved to separate issues (decision 2).

## Approaches

| Approach | Trade-off |
|---|---|
| **A. Chunk in place (chosen)** | Same optimizer and objective; derivative memory is bounded. Agrees with stratified least squares only where regularization and shear weighting add nothing. |
| B. Out-of-core solver | Reuses a chunked solver, but changes results wherever those terms are active. |
| C. Stratified least squares | About 5 lines; no memory relief. |

## Design

### Chunked evaluation

New model-agnostic module `strategies/hybrid_streaming_chunked.py`. It takes a per-chunk data term `s(p, rows)`, an
optional penalty `R(p, S)` and a chunk size, and returns the value, gradient and Hessian of `F(p, S) = S + R(p, S)`,
where `S(p)` is the sum of `s` over all chunks.

- Data term: `s = sum(w_i * r_i^2)`, with `r_i` the sigma-weighted residual (0 where sigma is not usable) and `w_i`
  the current shear weight (1 when layer 5 is off). This is today's sum, split by rows.
- Penalty: the existing `compute_regularization_jax(p, S / n, n)`, unchanged; `n` is the full row count. No second copy
  of its formula, so both the relative and the absolute mode work.
- Gradient: `F_p + F_S * grad(S)`.
- Hessian: `J' M J + F_S * hess(S)`, where `J = [I; grad(S)']` and `M` is the second derivative of `F` in `(p, S)`.
- Chunk size: the existing streaming `chunk_size` setting (default 10,000 rows).
- Chunks are accumulated one after another, outside the differentiated computation. Mapping over all chunks at once,
  or differentiating one unrolled loop, would not bound memory.
- `n` is the row count after today's diagonal filter, including rows with unusable sigma. The penalty is evaluated once.

`HierarchicalOptimizer` is unchanged. It calls the loss and gradient as ordinary Python functions, so a loop over
chunks fits behind the same two callbacks. Its outer-iteration hook keeps its cadence: the shear weight table stays an
explicit compiled input, fixed while one evaluation is differentiated, and a fixed `phi0` stays a no-op. The gradient
monitor receives the full accumulated loss and gradient once per gradient call.

### Uncertainties

The rank check used by the out-of-core route (`_inverse_normal_matrix`) moves to the shared covariance module and
replaces the "smallest eigenvalue at or below zero" test. A Hessian that is non-finite, not positive-definite or
numerically rank-deficient gives NaN uncertainties with `covariance_is_placeholder=True`. No pseudo-inverse.
The covariance formula (`2 * s2 * inverse(H)`) and the degrees of freedom are unchanged: `s2` uses the final penalized
objective and today's per-mode denominator, and the published residual chi-squared and count stay separate.

The check runs on the symmetrized Hessian of the penalized objective, with the rank cutoff based on the number of rows
accumulated. Regularization can give curvature in a direction the data alone do not identify, so a finite uncertainty
still means "identified by data plus penalty", as today. An inverse that is not finite is also a placeholder. Free
uncertainties become unknown; held ones stay zero.

### Time columns on the streaming route

`fit_with_stratified_hybrid_streaming` builds the theory on a grid of times taken from `t1` alone. When the `t1` and
`t2` rows hold different times, rows are moved to the wrong cell or dropped as diagonal. One check there, for every
branch it has (layer 2, the plain optimizer call and the whitened route): `unique(t1)` and `unique(t2)` must be exactly
equal. It reads the same rows the function fits (`chunks` or `*_flat`), all of them, before any branch choice and
before diagonal or sigma masking.

The error is a new subclass of `NLSQOptimizationError` in `optimization/exceptions.py`, as `NLSQNoObservationsError`
is (decision 3), with a message containing "one time axis". It reaches the caller of the public fit as an exception: no
handler between this function and a public fit entry may turn it into a fallback, a retry on another path, a failed
start or a failed result. The handlers there today (the streaming block of `run_stratified_ls_route`, `fit_nlsq_jax`
around the wrapper, the multi-start worker, `_run_start_safely` and both process-pool handlers) catch `ValueError`,
`RuntimeError` and other built-in types, so none changes. The new class must not derive from any type they catch. It
survives pickling with its type, which the process-pool path needs (multi-start picks its path from the `g2` count and
this route from the `g2_flat` count, so the pool can reach it). The whitened route's other refusal, times closer than
1e-15, stays a `ValueError` and keeps today's behaviour.

Limits, unchanged: when a time is missing from both columns, the route still integrates over the observed times in fixed
`dt` steps, and reads a per-pixel sigma grid by position among them. No package step found by text search passes
differing columns to a fit, so this concerns hand-built input.

### Parity with stratified least squares

Layer 2 drops rows where the two time indices are equal; stratified least squares drops rows whose times are within
1e-15. Layer 2 keeps its row selection, and parity is claimed only where both select the same rows (axis samples more
than 1e-15 apart).

### Removed

`device_info["data_streamed"]` and `not_streamed_reason`, the warning that goes with them, and their text in the docs
and the unreleased changelog entry.

The guide (`docs/source/theory/heterodyne_memory_strategy.rst`) also says that unequal time axes fall back to
stratified least squares. It changes to say that columns holding different times are an error. Equal columns with two
times within 1e-15 keep the whitened route's refusal and fallback.

## What users will notice

- Results equal today's apart from rounding. On a degenerate fit, rounding can lead the optimizer to a different end
  point.
- Some fits that show finite uncertainties today, not only very large ones, will show NaN, marked as a placeholder,
  when the curvature is rank-deficient.
- On the stratified streaming route, input whose two time columns hold different times is now an error. Today it is
  fitted with misplaced rows, or handed to another solver. The error is not a `ValueError`.
- Run time on this branch may rise or fall; it has not been measured.

## Tests

1. Value, gradient and Hessian with small, ragged chunks equal automatic derivatives of today's full-data loss
   (relative 1e-10), at non-symmetric parameter values, with non-uniform shear weights, both regularization modes, and
   uneven sigma with some unusable rows.
2. A public fit forced onto layer 2 with more rows than the chunk size reports that layer 2 ran, and during the solve
   and the covariance no compiled evaluation covers more rows than the chunk size (a check that also fails if all
   chunks are mapped or differentiated together).
3. With regularization and shear weighting off, the objective at the same parameters equals the stratified
   least-squares sum of squares. Fitted values and uncertainties are not compared: the optimizers differ, and layer 2
   uses the full Hessian rather than the Gauss-Newton one. Checked on today's code with one synthetic 3-angle
   `laminar_flow` case with some unusable sigma rows: at three parameter points the two sums differ by at most 2.1e-16
   (relative).
4. A nearly singular and a non-finite Hessian each give a placeholder. A well-conditioned case gives the expected
   covariance and degrees of freedom.
5. Rows with differing `t1` and `t2` times, sent to each of the three streaming branches through the wrapper's route,
   raise the new error with no fallback. So do the public `fit_nlsq_jax` call, both without the adapter and after an
   adapter failure, and a public multi-start fit on its sequential path. On the pool path, with the executor replaced
   by an in-process one, the error leaves the runner with no sequential retry, and it keeps its type through a pickle
   round trip. Input carried only in `chunks` raises it from the streaming function
   directly. Rows with matching times fit, including a case where sigma masking leaves only the upper triangle and
   chunks whose own times differ.
6. `test_layer2_not_streamed.py`: the first test now asserts that no `data_streamed` record exists (approved).
7. `test_time_axes_the_branch_cannot_index_are_refused`: its differing-times case expects the new type; the
   close-spacing case keeps `ValueError` (approved, decision 3).

No other existing test is changed. If one needs it, ask first. In particular, the tests that patch `jax.hessian`
(`test_hybrid_streaming_singular_hessian.py`, which also expects the "singular" error log) and
`out_of_core._inverse_normal_matrix` (`test_count_and_sigma_gaps.py`) keep passing unchanged. A review by reading found no other
test that sends differing time columns to this route; the suite was not run for this.

## #104 (`two_component`)

Same module and same rank check. Its data term is the same sum of squared sigma-weighted residuals, and its model
already evaluates only the rows it is given. It keeps its scaling-first vector, aligned sigma, off-diagonal count in
`s2` and no-degrees-of-freedom handling, and has no shear weighting. After the solve it also evaluates the model on
every row, at the optimum and for the frozen-scaling baseline (raw sums for the report); those passes stay as they are
(decision 1). It gets its own branch after #98 merges, with tests 1, 2 and 4; test 1 there uses its own penalty and no
shear weights. The time-column check above is not part of #104.

## Decisions (user, 2026-12-01)

1. Final forward passes: "A (recommended): leave it and state the limit. It computes no derivatives, and the large-fit
   route added for #88 does the same." This also covers the two reporting passes in #104.
2. Scope of the input check: "A (recommended): narrow #98 to the chunked work plus one check on streaming input, in all
   its branches. Different times in `t1` and `t2` raise an error to you, with no fallback. The fit-entry check and the
   other routes' row handling move to new issues, which I'd file with your OK. This reverses your "At fit entry" choice
   and narrows your last one, and those faults stay until the issues are fixed." It replaces the earlier choices on a
   fit-entry axis check, 2-D grid layout and row input on all large-fit routes.
3. Exception type: "A (recommended): a new subclass of the project's NLSQ error. The codebase already does this for "no
   rows left to fit", so that streaming doesn't retry elsewhere. No handler needs changing, and a missed one can't
   swallow it. The cost is changing one existing test: its differing-times case would expect the new type. Code catching
   ValueError wouldn't catch it."

## Left to the builder

Function signatures, whether a value-only function is compiled for the loss, and test file layout.
