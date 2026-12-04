# Design: remove over-engineering around physics requirements (diffusion, homodyne, heterodyne)

Status: IMPLEMENTED on branch `chore/physics-overengineering-cleanup` (Tier A, tasks 1-7). Tier B untouched. Baseline: `main` @ `bfb1ef3`.
Evidence: independent read-only audits by Codex (`overeng_codex.md`) and Agy (`overeng_agy.md`)
in the session scratchpad, then re-checked by Claude against the code (caller counts, see "Verification").

## Intent and why

xpcsjax carries code that exists only to *promise* physics checks or to wrap physics kernels, but is never
executed on any fit path: unread template keys, test-only helper modules, duplicate diagonal/integral
implementations, and a few knobs whose accepted values the solver later rejects. This costs reading time,
test time and review surface, and some of it misleads users (templates advertise checks that do not run).
Goal: delete what is provably dead or duplicated, without changing any fit result.

## Goals

- G1. Remove code with zero production callers (verified), together with its tests and docs mentions.
- G2. Remove template/config keys that no code reads, so templates stop promising checks that never run.
- G3. Collapse duplicated physics helpers where one copy is dead (diagonal correction, heterodyne integrals).
- G4. Zero numerical change: `tests/parity/test_homodyne_engine_preservation.py` goldens (`rtol=1e-10`) and the
  engine-route parity tests pass unchanged; `make verify` green after every tier.

## Non-goals / anti-goals

- No new mechanism, abstraction or config option. Deletions and inlining only.
- Do not re-open settled contracts (CLAUDE.md "Contracts settled 2026-11", "Intentional v0.1 cuts",
  "Gap A is NOT a parity gap", engine route stays on the meshgrid evaluator, defensive `method != "nlsq"` guards,
  opt-in `NLSQAdapter`, deferred `analysis_mode` validation, two-value L5 sentinel).
- Do not loosen or regenerate golden tolerances to make a deletion pass. If a golden moves, the deletion was not dead: revert it.
- Do not delete a guard for a case only because real data (C020/C044) cannot hit it, unless the case is also unreachable by
  the shipped config surface (real-data rule: no tests/docs for cases data cannot hit, but cheap defensive guards stay).
- Anti-goal: a cleanup that breaks a public import without a stated decision. "Public" = re-exported at a package root
  (`xpcsjax/__init__.py`, `xpcsjax.core/config/data/viz/__init__`) OR documented under `docs/source/`. Public items are Tier B.
  A name only in a module-level `__all__` of an internal module is not public; its `__all__` entry is removed with it.

## Verification (what was re-checked by Claude)

Zero non-test references outside the defining module: `heterodyne_physics_utils.safe_sinc`; `heterodyne_jax_backend.compute_velocity_integral_matrix`
and `compute_transport_integral_matrix`; `heterodyne_models.DEFAULT_MODEL`; `heterodyne_core.fourier_extras` (always `{}`);
`nlsq/jacobian.py` (its three helpers; the live `compute_jacobian_stats` lives in `parameter_utils`); `optimization/numerical_validation.NumericalValidator`; `optimization/batch_statistics.BatchStatistics` (comment only); `data/config.validate_config_schema`; `jax_backend.vectorized_g2_computation`/`batch_chi_squared`/`validate_backend`/`get_performance_summary` (named only in the module `__all__`, not exported from `xpcsjax.core`);
`ParameterRegistry.validate_param_values`; `ParameterSpace.validate_values`; `GradientCollapseMonitor.get_response`/`compute_reset_params`
(definitions, one docstring example, tests only); template keys `angle_quality.*`, `multi_angle_validation.*`,
`phi_filtering.quality_control.{min_angles_required,max_angle_spread,validate_coverage,require_orthogonal_angles}` (no reader in `xpcsjax/`).
Round-1 corrections: `heterodyne_views` is documented in three user guides (moved to Tier B); `HeterodyneModel.compute_g1_reference/sample` are public methods of a lazy-exported, Sphinx-documented class (moved to Tier B); the `static_ref`/`static_both` tightening was dropped (`NLSQConfig.validate()` is not on the production path and `core/models.py:702` already rejects them).

Claims by one auditor that did **not** hold (rejected, see Tier C): removing `NLSQAdapter` (settled opt-in contract; its fallback time grid is
load-bearing for it), removing `HeterodynePhysicsAdapter` (live `isinstance` use in `viz/nlsq_plots.py`), removing the whole QC controller
(final-stage QC is live), removing `noise_scale` (deliberate PR #134 diagnostic, "keep current weights" decision).

## Approaches considered

1. **Tiered deletion, one PR per tier, parity-gated (recommended).** Tier A = verified-dead, no contract; Tier B = needs a maintainer call;
   Tier C = rejected. Each Tier A task: re-run the caller grep, delete code + its tests + doc/docstring mentions, run targeted tests + goldens + ruff.
   Trade-off: more PRs, but each is reviewable and revertable; matches the CLAUDE.md "incremental, parity-gated" convention.
2. **One big sweep.** Fastest, but one failing golden blocks everything and review is unmanageable (~10k lines claimed by one auditor, mostly unverified).
3. **Deprecate then delete.** Safe for external users, but the package is v0.1 with in-tree callers only; adds warnings code that this cleanup is meant to remove.
Pick: 1 (user handed the how; this is Claude's call).

## Scope by tier

### Tier A: proceed (verified dead or duplicated; low risk)

| ID | Target | Lines (approx) | Gate |
|---|---|---|---|
| A1 | heterodyne dead helpers: `heterodyne_physics_utils.safe_sinc` (decorator `:262` through `:283`, plus docstrings at `:17-18` (keep the closing `"""` at :19) and `math_primitives.py:14-17`), `heterodyne_jax_backend.compute_*_integral_matrix` (`:45-121`, decorators included), `heterodyne_models.DEFAULT_MODEL` (`:302`), empty `fourier_extras` (`heterodyne_core.py:4113,4157`) and `tests/core/test_heterodyne_integral_kernels.py` | ~170 | tests/core, tests/heterodyne |
| A3 | `nlsq/jacobian.py`, `optimization/numerical_validation.py`, `optimization/batch_statistics.py`; their `pyproject.toml:335` mypy override, `docs/source/api/modules.rst` entries and doc mentions; re-point live `compute_jacobian_stats` tests to `parameter_utils`; keep `test_heterodyne_return_shape.py` (parity fixtures) | ~650 | tests/optimization, parity, `make docs` |
| A4 | unused validators/helpers: `ParameterRegistry.validate_param_values`, `ParameterSpace.validate_values`, `heterodyne_physics_validators.validate_time_integral_safety` / `validate_correlation_inputs`, `jax_backend` `vectorized_g2_computation`, `batch_chi_squared`, `validate_backend`, `get_performance_summary` (+ `_get_performance_recommendations`) and their `__all__` entries; `get_device_info` stays | ~450 | tests/config, tests/core |
| A5 | `GradientCollapseMonitor.get_response`/`compute_reset_params` (`gradient_monitor.py:409-463`), docstring example and `docs/source/theory/anti_degeneracy.rst:231-235`; keep `reset()`, best-param state and the stored `response` config value | ~60 | tests/optimization/test_gradient_monitor.py, `make docs` |
| A6 | unread template keys in all 4 templates: the whole `phi_filtering.quality_control` mapping, `quality_control.angle_quality`, `quality_control.multi_angle_validation`; keep `quality_control.enabled` (live) | ~60 YAML lines | new template-key test, config/cli tests |
| A7 | duplicate diagonal code: loader `_correct_diagonal_batch`(+`_jax`) and the unused `fallback_correct_diagonal_batch` parameter; preprocessing private basic/statistical/interpolation copies and the then-unused `scipy.stats` import. Keep `core/diagonal_correction.py` and the `_diagonal_corrected` marker | ~210 | diagonal tests, parity |
| A8 | optional: `create_time_integral_matrix` reuses `trapezoid_cumsum` (`physics_utils.py:234-236`) only if bit-identical | ~3 | core tests, parity |

(A2, the 1-D heterodyne g1 helpers, moved to Tier B9. Dropped: the `static_ref`/`static_both` tightening, and A9, the duplicate failed-fit rewrite in `service/fit_quality.py`, a commented deliberate guard.)

### Tier B: needs a maintainer decision (do NOT implement without it)

- B1 `data/memory_manager.py` (1,043 lines): loader uses only the background pressure thread + `shutdown()`. Past fixes (PR #33) show it is maintained; decide keep/shrink.
- B2 QC stage-result cache + write-only `_quality_history` (~105 lines) and the `generate_quality_reports` surface.
- B3 public re-exports: `data/config.py` + `data/validators.py` (905 lines), `DiffusionModel`/`ShearModel`/`compute_g1_shear`, `compute_diagonal_overlay_stats`, `heterodyne_models.HeterodyneModelBase` ABC.
- B4 `config/physics_validators.py`, `heterodyne_physics_validators.py` (remaining), `physics_validation_base.py`: `ParameterManager.validate_physical_constraints` has no non-test caller per one auditor, kept as load-bearing by the other. Resolve by grepping CLI/service/GUI first.
- B5 `static_isotropic` vs `static_anisotropic`: same params, same kernel; template prose claims "single global scaling". Merge, or only fix the docs/templates.
- B6 phi-filtering triple system (`angle_filtering.py`, `filtering_utils.py`, `phi_filtering.py`).
- B8 `nlsq/heterodyne_views.py` (`per_angle_chi2`, `reconstruct_per_angle_scaling`): documented in `docs/source/user_guide/heterodyne_workflow.rst`, `interpreting_results.rst`, `examples/heterodyne_multiangle.rst`; no in-package caller. Decide: keep as supported post-fit API, or delete with the three doc sections.
- B9 `HeterodyneModel.compute_g1_reference`/`compute_g1_sample` (+ `heterodyne_models.py:199-273` implementations): public methods of the lazy-exported class, in the Sphinx API docs, no in-tree caller.
- B10 `jax_backend.get_device_info`: zero callers, left untouched by A4 pending a decision.
- B7 parallel heterodyne stacks (`heterodyne_memory.py`, `heterodyne_config.py`, `heterodyne_parameter_manager.py`): multi-thousand-line, parity-sensitive; needs its own spec.

### Tier C: rejected / settled (listed so they are not re-flagged)

`NLSQAdapter` and `FALLBACK_TIME_GRID_SIZE`; `HeterodynePhysicsAdapter`; `HeterodynePointwiseEvaluator` seam; `noise_scale`; live final-stage QC; instrument-settings checker;
parameter registry; L1-L5 layers and keep-better gates; opt-in global escapes; two-value L5 sentinel; deferred mode validation.

## Constraints

- uv/`make` commands only; one pytest process at a time per task; the final task runs `make verify` (workers capped with `PYTEST_XDIST_AUTO_NUM_WORKERS=6`), `make docs` (sphinx `-W`) and `make test-full-local` alone. The default `tests/parity` run is structural plus fixed-residual; the end-to-end value compare needs `XPCSJAX_RUN_ENGINE_PARITY=1` (set by `make test-full-local`).
- New public symbols/re-exports: none. Removed public symbols: only in Tier B after a decision.
- After code changes: `graphify update .`, separate generated-files commit.
- Tests that only pin a deleted symbol are deleted with it; any other test that fails means the code was live: stop and re-classify.

## Left to the builder

Exact line ranges (re-grep before each delete; numbers above are from `bfb1ef3`), ordering inside a tier, and whether a tier splits into more than one commit.

## Success criteria

- Per task: targeted tests, `tests/parity`, ruff and `uv run mypy xpcsjax` (CI hard gate) clean. After the last task: `make verify`, `make docs` and `make test-full-local` green, goldens unregenerated.
- Net lines removed reported per task (Tier A estimate: ~1,600 lines of source+tests excluding Tier B).
- None of the removed A6 QC keys appears in any template (checked by `tests/config/test_template_keys_are_read.py`); live keys such as `quality_control.enabled` are kept. Other unread template keys are out of scope.

## Outcome (2026-12-04)

Implemented natively, one commit per task, on `chore/physics-overengineering-cleanup`; pushed as PR #136 (open, not merged).

| Task | Commit | Result |
|---|---|---|
| 1 (A1) heterodyne dead helpers | `80af5ea` | done, +0/-175 |
| 2 (A3) test-only optimization modules | `8197ecd` | done, +16/-871; `test_recovery_and_numerical.py` held only `NumericalValidator` cases and was deleted whole |
| 3 (A4) unused validators/helpers | `a293445` | done, +2/-536 |
| 4 (A5) gradient-monitor response API | `934aa5a` | done, +7/-89; docs wording now says `response_mode` is logged/reported only |
| 5 (A6) unread QC template keys | `1330be3` | done, +62/-87 (includes the new `tests/config/test_template_keys_are_read.py`) |
| 6 (A7) duplicate diagonal code | `49a0461` | done, +18/-257 |
| 7 (A8) trapezoid reuse | `338e229` | done, +1/-3; matrix and gradient bit-identical (n=1, 2, 1000, mixed scale) |

Net (everything except `graphify-out/` and the spec/plan; includes `pyproject.toml` and `docs/source`): 38 files, +129/-2157 lines. Gates: `make verify` 3961 passed, `make test-full-local` 3964 passed (forced golden compare, goldens unregenerated), `uv run mypy xpcsjax` clean, `make docs` zero warnings. The `F` seen on `bfb1ef3` did not recur.

Rulings: Task 3 and Task 5 also removed a stray blank line (formatting); Task 2 kept `docs/source/development/testing.rst:119` unchanged (its example test file survives); Task 4's docstring example keeps the `if` and replaces its body with a `break`.

Review (Codex implementation, Agy plan parity): both CLEAN. Fixed: Codex docstring nit (`490e791`). Not changed: Agy's `numpy_gradients_available` dead-code claim (the source comment marks it a deliberate one-release compat shim).

Follow-ups after review (PR #136): tidy commit `7a7cae2` (unused alias, empty `TYPE_CHECKING` blocks, three stale docstrings) and `f863ba3` (resolved the items first deferred: dead `batch_statistics` branch in `wrapper.py`, write-only `GradientMonitorConfig.reset_per_angle_to_mean`/`lambda_multiplier_on_collapse`, `NLSQNumericalError`, `numpy_gradients_available`). Still open: B10 `jax_backend.get_device_info`.
