# Equal bounds on contrast/offset and on direct solver calls (#103, #105)

Rule (owner, same as #100): equal `min`/`max` holds the value. Zero uncertainty, not
counted in dof, on every route and per-angle mode. An error is raised only where holding
is impossible, naming the parameter.

## #105 — direct `NLSQAdapter.fit` / `NLSQWrapper.fit`

Cause: `fit_nlsq_jax` resolves the held physical parameters and passes
`resolved_physical`; direct callers pass `None`, so an equal pair reaches nlsq.
Fix: `resolve_physical_for_direct_call` (parameter_utils) builds the same resolution
from the config when `resolved_physical` is `None`. Tests: adapter, standard,
out-of-core, sequential rows (`test_equal_bounds_direct_calls.py`).
`ParameterManager.set_bounds` (two_component) holds on equal bounds and rejects tied
parameters; `reseed_initial_values` keeps held values and warns.

## #103 — scaling

`ResolvedPhysicalParameters` gains `held_contrast` / `held_offset`.

| Route | Treatment |
|---|---|
| homodyne standard (`constant`/`averaged`/`individual`, static) | strip held head slots, restore after solve; dof and `n_solver_params` subtract them; `constant` freezes the quantile scaling at the held value |
| homodyne out-of-core | `free_idx` mask extended to the head; dof `+ n_phi` per held scaling |
| homodyne sequential | head starts at the held value; bounds already equal, so the solve strips it |
| two_component in-memory, engine route, constant | `NLSQAdapter` (heterodyne) strips equal-bounds slots generically and restores; `metadata["n_held"]` feeds dof |
| CMA-ES, multistart, hybrid streaming, >= 1M stratified, homodyne `NLSQAdapter` | cannot hold yet: `ValueError` naming the parameter |

`fourier` is not a per-angle mode on these paths (homodyne has none; the two_component
resolver rejects it), so it is untouched.
