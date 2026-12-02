# Progress - hold equal-bounds scaling on the large routes (#121)

Branch fix/hold-scaling-large-routes, off origin/main.

Ruling: strip held head slots from the solver vector and restore them at the solver boundary (the
  physical-parameter pattern), covariance expanded with zero rows/cols - one mechanism on all four
  routes - cost if wrong: a route that builds its own vector layout would miss the strip.

Ruling: layers 2-4 and group-variance regularization are skipped while a head slot is held - they
  address the full per-angle layout - cost if wrong: less anti-degeneracy help on a held fit; status
  `skipped_held_scaling` makes it visible.

Ruling: averaged DOF keeps the expanded constrained model, so a held shared slot removes n_phi
  parameters - matches the existing averaged DOF contract - cost if wrong: reduced chi^2 off by
  n_phi in dof on held averaged fits.

Ruling: constant mode needs no strip - the frozen quantile value is overwritten with the held one -
  cost if wrong: none seen (pinned by tests).

Ruling: homodyne stratified-LS chi^2 is not comparable with the in-memory route on tiny fixtures,
  so those tests check the invariants + solver vector length + DOF, not a chi^2 oracle - cost if
  wrong: a numeric regression there is caught only by the neighbour tests.

Ruling: NLSQHeldScalingNotSupportedError and the reject_held_scaling* helpers are deleted, all four
  routes hold - cost if wrong: external code importing the exception breaks (it was unreleased).

Ruling: dropping layer 2 on a held individual hybrid solve keeps the weights by dividing data and
  model by sigma (the whitened-route helpers) - the plain optimizer takes no sigma - cost if wrong:
  a different chi^2 scale than the layer-2 path on the same data (same weighted objective, ordinary
  optimum).

Ruling: a held value comes from the bound, never from a start vector or a mean of copies; a
  caller's full-vector start is overwritten at held slots - cost if wrong: none (a held value is the
  bound by contract).

Ruling: a held slot stays an exact zero row/column in a placeholder covariance; the free block is
  NaN - the value is known even when the rest is not - cost if wrong: consumers reading NaN as
  "unknown" see 0 for a held slot.

Ruling: averaged mode still refuses a per-angle hold that only some angles carry, though a bound
  intersection could honour it (declined by the lead) - cost if wrong: such a config is rejected
  with a clear error instead of fitted.
