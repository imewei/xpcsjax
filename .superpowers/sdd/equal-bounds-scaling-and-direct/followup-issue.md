# Follow-up issue draft (hold scaling on the two large-data routes)

**Title:** Equal min/max bounds on contrast/offset: hold the value on the hybrid streaming and
>= 1M-point stratified least-squares routes

## Observed

After #103 / #105 (PR #119), equal `min`/`max` bounds on `contrast` or `offset` hold the value on
every route except two. On the hybrid streaming route and on the stratified least-squares route
(>= 1M points), homodyne (`laminar_flow`, static modes) and `two_component`, a held scaling value
raises `xpcsjax.optimization.exceptions.NLSQHeldScalingNotSupportedError` before the route's own
preparation (and at the start of each strategy function). No other route is affected; nothing
fits the held slot silently.

For a dataset that fits in memory only on one of these routes, the user must give the parameter a
range. This departs from the owner rule (error only where holding is impossible). Codex checked
that holding is representable on both routes.

## Expected

The held value is kept, its uncertainty is zero, and it is not counted in the degrees of freedom,
in every `per_angle_mode`, on both routes, for both models. No `NLSQHeldScalingNotSupportedError`
remains.

## Layout work

- **Hybrid streaming (homodyne `strategies/hybrid_streaming.py`, heterodyne
  `strategies/heterodyne_hybrid_streaming.py`):** carry the free mask through the scaling/physics
  block split, the chunked residual and penalty callbacks (L2/L3/L4), and the covariance and
  result assembly (held slots: value from the bounds, zero uncertainty, structural-zero
  covariance, DOF without them). Constant mode already has a frozen scaling representation:
  applying the held bound there needs no solver-vector reduction.
- **Stratified least squares (homodyne `strategies/stratified_ls.py`, heterodyne
  `heterodyne_stratified_ls.py`):** heterodyne already builds the configured scaling bounds and
  calls the holding adapter for its baseline. Extend it by preserving the mask in the alternate
  layer solves, the fallback comparisons, the Jacobian covariance and the DOF assembly. Homodyne
  needs the same mask through its residual and covariance steps.

## Done when

- Tests (per route, per model, per `per_angle_mode`) assert the held value, zero uncertainty and
  the DOF without it; a no-hold fit is unchanged against main.
- `reject_held_scaling` / `reject_held_scaling_bounds` and the pre-flight in
  `NLSQWrapper.fit` and the heterodyne dispatcher are removed, together with
  `NLSQHeldScalingNotSupportedError` and the tests that pin it.
- CHANGELOG and `docs/source/user_guide/configuration.rst` drop the known-limit paragraph.
