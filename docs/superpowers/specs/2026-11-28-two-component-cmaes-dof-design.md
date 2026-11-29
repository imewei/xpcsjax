# two_component: observation counts, CMA-ES pixels and large-data covariance

Approved 2026-11-28. Closes #86.

## Intent

A zero-weight pixel is not an observation, and an uncertainty that comes from a
rank-deficient Jacobian must not look measured. Four places still break one of
these rules.

## Changes

1. **Large-data stratified covariance** (reachable from `fit_nlsq`, >= 1M points).
   The host-side recompute runs the existing `rank_deficient_covariance` check
   before inverting. A clean `f0`/`f2` pair gives the same labelled
   pseudo-inverse as the other paths; any other deficiency is unknown (all-NaN,
   `covariance_is_placeholder`). The R factor is built in row blocks, so the
   check adds no second copy of the Jacobian. `laminar_flow` calls the shared
   estimator without the check and is unchanged.
2. **CMA-ES warm-start skip** counts contributing rows, not residual rows, in
   both joint call sites. The single-angle gate additionally requires more
   observations than parameters. Reported chi-squared does not change.
3. **#86, single-angle CMA-ES search** (direct callers only) minimises the same
   residual as the local fit and the comparison. When CMA-ES wins, its
   covariance is put on the observation count.
4. **Sequential aggregate** (direct callers with `config=None`) reports physics
   uncertainties as unknown when any angle lacks a covariance.

Change 2 supersedes the 2026-11-25 maintainer decision that left the CMA-ES
warm-start skip test unchanged.

## Review fixes (PR #90)

- A joint fit with no data degrees of freedom is flagged
  `covariance_is_placeholder` also after a global escape.
- The single-angle search takes a zero target, so it checks the fitted pixels
  for `NaN` and infinity itself and raises, as `main` does.
- A single-angle CMA-ES covariance that is infinite, or has no degrees of
  freedom, is `NaN`.
- The search reuses the local fit's residual function.

## Not changed

- Streaming covariance rank check: #88.
- Published chi-squared with no degrees of freedom.
- `laminar_flow`.

## Approaches

- **Fix #86 and the sequential case** (picked): small, and the functions are
  still callable.
- **Close #86 as unreachable:** no code, but a direct call keeps failing.
- **Remove the single-angle chain:** a larger change that nobody asked for.
- **Report unknown for every large-data recompute:** simpler, but drops usable
  uncertainties that the other paths keep.

## Checks

One failing test per change first. Single-angle CMA-ES results compared with
`main` before and after. No existing test is expected to change; a failure is a
question for the maintainer.
