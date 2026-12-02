# Equal bounds on contrast/offset and on direct solver calls (#103, #105)

Rule (owner, same as #100): equal `min`/`max` holds the value. Zero uncertainty, not
counted in dof, on every route and per-angle mode. An error is raised only where holding
is not (yet) done, naming the parameter: hybrid streaming and the >= 1M stratified route.

## #105 — direct `NLSQAdapter.fit` / `NLSQWrapper.fit`

Cause: `fit_nlsq_jax` resolves the held physical parameters and passes
`resolved_physical`; direct callers pass `None`, so an equal pair reaches nlsq.
Fix: `resolve_physical_for_direct_call` (parameter_utils) builds the same resolution
from the config when `resolved_physical` is `None`. Tests: adapter, standard,
out-of-core, sequential rows (`test_equal_bounds_direct_calls.py`).
`ParameterManager.set_bounds` (two_component) holds on equal bounds and rejects tied
parameters; `reseed_initial_values` keeps held values and warns.

## #103 — scaling

`ResolvedPhysicalParameters` keeps the scaling bounds as supplied (`head_lower` /
`head_upper`); a slot with equal bounds is held, compact or dense head alike.

- **homodyne standard** (`constant` / `averaged` / `individual`, static): strip held head
  slots, restore after the solve; dof and `n_solver_params` count represented slots
  (`n_phi` per slot only on the expanded `averaged` basis); `constant` freezes the
  quantile scaling at the held value.
- **homodyne out-of-core**: `free_idx` mask extended to the head; held scaling uncertainty
  is restored on the NaN-covariance branch too.
- **homodyne sequential**: the strategy restores held values from the bounds, not the
  seed, so per-angle initial overrides cannot move them.
- **homodyne adapter, CMA-ES, multistart**: the whole-vector strip / restore of the
  physical slots now covers the scaling head.
- **two_component** in-memory, engine route, constant, escapes: the heterodyne
  `NLSQAdapter` and `NLSQWrapper` strip equal-bounds slots of any parameter;
  `_fit_with_cmaes_held` does the same for the CMA-ES search; the hold mask comes from
  the problem's bounds, so a reverted floor keeps it.
- **not yet supported** (hybrid streaming, >= 1M stratified, homodyne and two_component):
  `NLSQHeldScalingNotSupportedError`, raised before the route's own preparation (public
  homodyne dispatch normalises the data first) and at the start of each strategy function.
  Holding is representable there; see `followup-issue.md`.

`fourier` is not a per-angle mode on these paths (homodyne has none; the two_component
resolver rejects it), so it is untouched.
