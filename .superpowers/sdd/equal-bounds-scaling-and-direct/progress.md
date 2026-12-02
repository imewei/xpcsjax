# Progress — equal bounds on scaling (#103) and direct calls (#105)

Branch fix/equal-bounds-scaling-and-direct, base f87f647.

Ruling: hold the value (owner answer, same rule as #100) — zero uncertainty, not in dof, every route and per-angle mode — the owner chose it over rejecting — cost if wrong: results that used to fail now return a fit at the bound value.
Ruling: direct callers get the same resolution as `fit_nlsq_jax` via one helper — #105 root cause is the missing `resolved_physical` — cost if wrong: direct callers' `fixed_parameters`/`active_parameters` now also apply (they were ignored before).
Ruling: routes that cannot hold a scaling slot raise `ValueError` naming it (CMA-ES, multistart, hybrid streaming, >= 1M stratified, homodyne `NLSQAdapter`) — owner allows an error only where holding is impossible; these run their own vector layouts — cost if wrong: a user who set equal scaling bounds with CMA-ES enabled now gets an error instead of a silent ignore.
Ruling: two_component holds in the heterodyne `NLSQAdapter` (generic equal-bounds strip) — one choke point covers in-memory, engine route and constant — cost if wrong: a new heterodyne route that bypasses the adapter would ignore the value.
Ruling: homodyne `NLSQAdapter` raises instead of holding — `fit_nlsq_jax` already falls back to `NLSQWrapper`, which holds — cost if wrong: a direct adapter caller must switch to the wrapper.
Ruling: `fourier` untouched — not a per-angle mode on these paths — cost if wrong: none seen.
Ruling: two_component constant mode needed no code — the frozen scaling is clipped to the bounds, which equal the held value — pinned by a test — cost if wrong: the test fails.
Ruling: `set_bounds` equal pair on a tied heterodyne parameter raises ValueError — from_config rejects the same case — cost if wrong: callers that tied and pinned in code now get an error.
Ruling: heterodyne equal-bounds hold does not apply `fixed_parameters: {contrast: ...}` — separate pre-existing gap (it is ignored today) — cost if wrong: filed as follow-up, not fixed here.

Status: implemented, tests green for the two new files; full verification pending.
