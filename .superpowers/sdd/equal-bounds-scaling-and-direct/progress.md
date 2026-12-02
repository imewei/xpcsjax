# Progress — equal bounds on scaling (#103) and direct calls (#105)

Branch fix/equal-bounds-scaling-and-direct, base f87f647.

Ruling: hold the value (owner answer, same rule as #100) — zero uncertainty, not in dof, every
  route and per-angle mode — the owner chose it over rejecting — cost if wrong: results that used
  to fail now return a fit at the bound value.

Ruling: direct callers get the same resolution as `fit_nlsq_jax` via one helper — #105 root cause
  is the missing `resolved_physical` — cost if wrong: direct callers'
  `fixed_parameters`/`active_parameters` now also apply (they were ignored before).

Ruling: two_component holds in the heterodyne `NLSQAdapter` (generic equal-bounds strip) — one
  choke point covers in-memory, engine route and constant — cost if wrong: a new heterodyne route
  that bypasses the adapter would ignore the value.

Ruling: `fourier` untouched — not a per-angle mode on these paths — cost if wrong: none seen.

Ruling: two_component constant mode needed no code — the frozen scaling is clipped to the bounds,
  which equal the held value — pinned by a test — cost if wrong: the test fails.

Ruling: `set_bounds` equal pair on a tied heterodyne parameter raises ValueError — from_config
  rejects the same case — cost if wrong: callers that tied and pinned in code now get an error.

Ruling: heterodyne equal-bounds hold does not apply `fixed_parameters: {contrast: ...}` — separate
  pre-existing gap (it is ignored today) — cost if wrong: filed as follow-up, not fixed here.

Ruling: the two routes that cannot strip a scaling slot (hybrid streaming, >= 1M stratified;
  homodyne and two_component) raise one public `NLSQHeldScalingNotSupportedError` before data
  preparation — it derives from `NLSQOptimizationError`, not `ValueError`, so no fallback handler
  turns it into a failed result — owner allows an error only where holding is impossible
  (supersedes the earlier ValueError rejections) — cost if wrong: large datasets with a held
  scaling value must give it a range.

Ruling: CMA-ES, multistart (homodyne and two_component, nested and flat), and the homodyne
  `NLSQAdapter` hold instead of raising — the physical strip/restore generalises to the whole
  vector, so no new mechanism — supersedes the earlier rejections — cost if wrong: a search that
  mis-restores the head would report a non-held value (pinned by tests on every mode).

Ruling: `ResolvedPhysicalParameters` keeps the supplied scaling bounds (`head_lower`/`head_upper`)
  and exposes `head_hold(n)`; `held_contrast` / `held_offset` are gone — a dense head can hold
  some slots and not others, which two scalars cannot say — cost if wrong: none seen; every user
  went through the new accessor.

Ruling: sequential restores held values from the bounds, not the seed — per-angle initial
  overrides rewrite the seed after the hold — cost if wrong: the strategy trusts `lower == upper`
  to mean held, as before.

Ruling: the hold mask in the heterodyne joint paths comes from the problem's bounds, not from a
  solver result — a reverted floor or a global escape discards the result but not the bounds —
  cost if wrong: none; a held slot cannot move by definition.

Ruling: the legacy averaged path keeps a solver count (`n_total - n_held`, what the solver scaled
  its covariance with) and a reporting count (expanded model) — unequal bounds then stay byte-
  identical to main — cost if wrong: the covariance rescale would shift for unequal bounds.

Ruling: direct `fit_nlsq_jax` (two_component, one angle) returns the full physics vector when a
  parameter is held; the sequential chain passes `_varying_only=True` — the chain aggregates the
  varying layout — cost if wrong: a caller that read the varying layout from the public call now
  sees the full one, but only when something is held.

Ruling: direct `fit_nlsq_multi_phi` with every physics parameter held in `constant` mode raises a
  `ValueError` naming the cause — nothing is left to optimise — cost if wrong: none; it used to
  fail after retries with no message.

Ruling: independent chi-squared oracle only for two_component (recomputed with the public
  `compute_residuals`); not for homodyne — the homodyne fit statistic is a robust-loss cost on the
  engine's own residual, which a test cannot rebuild without copying the engine — cost if wrong: a
  homodyne held-value regression would show as a wrong parameter, not a wrong statistic.

Ruling: the OOC scalar-scaling count (`per_angle_scaling=False`) has no test — the wrapper rejects
  that mode, so only a direct strategy call reaches it — cost if wrong: an unreachable-by-wrapper
  miscount.

Status: review round 1 applied; full verification below.
