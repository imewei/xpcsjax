# two_component layer-2 chunked streaming (#104) Implementation Plan

**Goal:** The layer-2 (hierarchical, `individual` scaling) branch of
`fit_with_stratified_hybrid_streaming_heterodyne` evaluates its loss, gradient and
Hessian in chunks of `chunk_size` rows, and reports a nearly singular Hessian as an
unknown covariance.

**Architecture:** Reuse the #98 pieces unchanged: `ChunkedObjective`
(`strategies/hybrid_streaming_chunked.py`) for the chunked loss, gradient and Hessian, and
`covariance.hessian_covariance` for the covariance and its rank check. The data term is the
sum over rows of the sigma-weighted squared residual; the adaptive penalty (L3) is the
`penalty(params, S)` argument, applied once on the accumulated sum.

**Spec:** `docs/superpowers/specs/2026-12-01-layer2-chunked-streaming-design.md` (#98) and
issue #104. Decisions carried over: chunk in place; no pseudo-inverse; NaN covariance with
`covariance_is_placeholder=True`; chunk size from the existing streaming config
(`cfg.chunk_size`).

## Interfaces

- Consumes: `ChunkedObjective(data_term, rows, *, chunk_size, penalty)`,
  `.value_and_grad(params, aux=None)`, `.hessian(params, aux=None)`, `.n_rows`;
  `hessian_covariance(H, s2, count) -> ndarray | None`.
- Produces: no new public names. The L2 branch's `pcov` placeholder becomes all-NaN
  (was identity).

## Tasks

### Task 1: chunked loss, gradient and Hessian in the L2 branch

Files: `strategies/heterodyne_hybrid_streaming.py`,
`tests/optimization/test_layer2_chunked_heterodyne.py`.

- [ ] Tests: loss and gradient equal the full-data ones (no L3); with L3 the loss and gradient
  agree between a small chunk and one chunk; the Hessian equals the full-data one (no L3);
  and the Hessian handed to the covariance equals the full weighted loss plus ONE penalty
  (uneven sigma, masked pixels, `relative` and `absolute`).
- [ ] Test `test_heterodyne_layer2_compiles_nothing_larger_than_a_chunk`: rows per compiled
  evaluation (solve and covariance) never exceed `chunk_size`.
- [ ] Run both: they fail (full-data evaluation).
- [ ] Replace `_hier_loss`, `_loss_jax`, `_value_and_grad` by `ChunkedObjective`; `_hier_grad`
  keeps the L4 monitor call.
- [ ] Run: pass.

### Task 2: unknown covariance for a nearly singular Hessian

- [ ] Test `test_heterodyne_layer2_nearly_singular_hessian_gives_nan_covariance`: a Hessian
  with a ~1e-14 relative eigenvalue (positive-definite to `eigvalsh`) gives an all-NaN `pcov`
  and `covariance_is_placeholder=True`. Fails before (old check: `eigvalsh.min() <= 0`).
- [ ] Replace the inline eigenvalue/inverse checks by
  `hessian_covariance(H, s2, objective.n_rows)`; placeholder is all-NaN, logs say
  "NaN placeholder" and name a non-finite Hessian separately from a rank failure.
- [ ] Update the four existing L2 covariance tests in `test_heterodyne_hybrid_streaming.py`
  (identity -> NaN; patch `ChunkedObjective.hessian` instead of `jax.hessian`).

### Task 3: docs and changelog

- [ ] `CHANGELOG.md` (Unreleased, Changed), `docs/source/theory/heterodyne_memory_strategy.rst`,
  `docs/source/theory/heterodyne_anti_degeneracy.rst`, `CLAUDE.md` L2 bullets.
