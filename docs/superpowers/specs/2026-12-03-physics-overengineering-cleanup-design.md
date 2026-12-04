# Design: remove over-engineering around physics requirements (diffusion, homodyne, heterodyne)

Status: Tier A (tasks 1-7) IMPLEMENTED and merged (PR #136, `main` @ `dd7beb8`). Tier B rulings recorded below and implemented on branch `chore/tier-b-rulings` (not yet merged), except B4, B6 and B7. Baseline: `main` @ `bfb1ef3`.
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

Implemented natively, one commit per task, on `chore/physics-overengineering-cleanup`; merged as PR #136 (squash `dd7beb8` on `main`).

| Task | Commit | Result |
|---|---|---|
| 1 (A1) heterodyne dead helpers | `80af5ea` | done, +0/-175 |
| 2 (A3) test-only optimization modules | `8197ecd` | done, +16/-871; `test_recovery_and_numerical.py` held only `NumericalValidator` cases and was deleted whole |
| 3 (A4) unused validators/helpers | `a293445` | done, +2/-536 |
| 4 (A5) gradient-monitor response API | `934aa5a` | done, +7/-89; docs wording now says `response_mode` is logged/reported only |
| 5 (A6) unread QC template keys | `1330be3` | done, +62/-87 (includes the new `tests/config/test_template_keys_are_read.py`) |
| 6 (A7) duplicate diagonal code | `49a0461` | done, +18/-257 |
| 7 (A8) trapezoid reuse | `338e229` | done, +1/-3; matrix and gradient bit-identical (n=1, 2, 1000, mixed scale) |

Net of the seven tasks and the follow-up commits (`git diff --shortstat bfb1ef3..dd7beb8 -- . ':!graphify-out' ':!docs/superpowers'`, includes `pyproject.toml`, `docs/source` and the CI timeout change): 40 files, +141/-2164 lines. Gates: `make verify` 3961 passed, `make test-full-local` 3964 passed (forced golden compare, goldens unregenerated), `uv run mypy xpcsjax` clean, `make docs` zero warnings. The `F` seen on `bfb1ef3` did not recur.

Rulings: Task 3 and Task 5 also removed a stray blank line (formatting); Task 2 kept `docs/source/development/testing.rst:119` unchanged (its example test file survives); Task 4's docstring example keeps the `if` and replaces its body with a `break`.

Review (Codex implementation, Agy plan parity): both CLEAN. Fixed: Codex docstring nit (`490e791`). Not changed: Agy's `numpy_gradients_available` dead-code claim (the source comment marks it a deliberate one-release compat shim).

Follow-ups after review (PR #136): tidy commit `7a7cae2` (unused alias, empty `TYPE_CHECKING` blocks, three stale docstrings) and `f863ba3` (resolved the items first deferred: dead `batch_statistics` branch in `wrapper.py`, write-only `GradientMonitorConfig.reset_per_angle_to_mean`/`lambda_multiplier_on_collapse`, `NLSQNumericalError`, `numpy_gradients_available`). `jax_backend.get_device_info` (B10) was ruled in the Tier B section below.

## Tier B rulings (2026-12-04)

Decided after re-checking each item against `main` @ `dd7beb8`; the two claims that needed a
runtime check (B1, B2) were verified by Codex running real code. Evidence is the caller counts,
the loader wiring and the coverage run, not the original notes above. Implemented on branch
`chore/tier-b-rulings` except where marked.

| Item | Ruling | Evidence and cost |
|---|---|---|
| B1 `data/memory_manager.py` | Keep the module; **trim the 6 non-live definitions** (~86 lines of definitions; the orphaned history buffer, its lock, `_last_gc_time` and an import bring the file to 5 insertions, 122 deletions) | The loader builds it by default and its pressure callbacks adjust GC thresholds. A real loader run recorded zero calls, and coverage over seven test selections (26 passing cases) reached none of them from production code. No dynamic route (`getattr`, partial, re-export, docs, config map) exists to: `MemoryManagerError`, `MemoryPressureError`, `AllocationError`, `MemoryStats.get_pressure_level`, `MemoryPressureMonitor.get_pressure_trend` (test-only), `AdvancedMemoryManager._optimize_garbage_collection` (test-only). `_cleanup_active_monitors` is live (`atexit`). `get_pressure_trend` was the only reader of `_pressure_history` (one writer in `_update_stats`, one reader, checked across source, tests and docs on `main`), so the buffer, its lock and `_last_gc_time` went too. Cost: the three exception names stop being importable from `memory_manager`; two tests that guarded fixes in the removed methods are gone. |
| B2 QC cache and history | Delete `_quality_history` and `save_quality_history` only; **keep the stage-result cache** | `_quality_history` was appended to and never read. The cache is read (`_check_incremental_cache`, called when `incremental_validation` and a `previous_result` are set). Run on a real controller: a reused controller got 3 hits on a second pass, a fresh one got 0. The stock loader builds a new `DataQualityController` per load (`xpcs_loader.py:911`, `:1633`), so the cache never hits in this package's own pipeline. The GUI, service and CLI never touch the QC directly: they call `load_xpcs_data(config_dict=...)`, which builds a fresh loader per call, and no controller is stored on an object, module global or cache anywhere in `xpcsjax/`. The cache works only for outside callers that keep any `DataQualityController` instance (built directly or through the public `create_quality_controller`) across calls. Kept as working public behavior. `generate_quality_reports` also kept: nothing in the package sets it True, so the report writer is unreachable from the CLI. That is a wiring question tied to B4. |
| B3 public re-exports | **Delete `data/config.py`** (551 lines); keep everything else | No importer in `xpcsjax/`; the only string references were the autogenerated Sphinx module stub and one docstring in `data/validators.py` (reworded). It also defined its own `XPCSConfigurationError`, a separate class from the one `xpcs_loader` defines and `xpcsjax.data` re-exports. Its 4 tests exercised only `validate_config_schema` (regression tests for code nothing called). Kept: `DiffusionModel`, `ShearModel`, `compute_g1_shear` (live, 10 source references), `compute_diagonal_overlay_stats` (documented, six tests call it), `HeterodyneModelBase` (base class of `TwoComponentModel`, which the public stateful `HeterodyneModel` wraps), `data/validators.py` (root re-export). |
| B4 physics validators | **Keep; decision still open.** No code change | No call outside `config/` to any of the seven names re-exported from `xpcsjax.config`. They are reachable only through `ParameterManager.validate_physical_constraints` and its heterodyne twin, neither of which has a production caller. So the validators never run in a real fit: the 2026-08-30 one-sided D_offset/D0 ratio fix (saved C045 run) corrected a check no fit path executes. Wire-in versus remove is a behavior decision. Recommendation: run them as non-fatal warnings at fit start. Needs its own change. |
| B5 static modes | **Keep both; fix wording only** | Same kernel, registry and pinned `per_angle_mode: "individual"` (`resolve_per_angle_mode_static_pinned`). The templates differ mainly in default phi filter (also a few tunables, e.g. the disabled-by-default multistart `n_starts`: 5 vs 10): isotropic keeps the window [-10°, 10°] (`fallback_to_all_angles: true`), anisotropic keeps two ranges. The angle filter that selects the fit angles (`data/angle_filtering.py`) uses the exact range (angles `[-14, -10, 0, 10, 14]` select `[-10, 0, 10]`) and ignores the templates' `tolerance` and `fallback_to_all_angles` keys: an empty or non-matching range list keeps all angles with a warning and never raises (the old template comments promised slack, keep-none and a strict-mode error; corrected in all four templates). A real run of both templates on angles `[-5, 0, 5, 45, 85, 90, 95]` selected `[-5, 0, 5]` for isotropic (9 optimized parameters: 3 physics + 6 scaling) and six angles for anisotropic (15 = 3 + 12); on `[45, 85, 90]` isotropic falls back to all three and anisotropic keeps two. The model does not enforce angle invariance: scaled g2 differs per angle through the per-angle contrast. So isotropic does NOT mean a single shared scaling pair: each kept angle gets its own pair, and the number kept depends on the data. The prose claiming a single or shared pair (`cli/config_generator.py`, the isotropic template header, parameter-count table, description and phi-filter comment, and `theory/homodyne_model.rst` in three places, `user_guide/analysis_modes.rst`, `user_guide/data_loading.rst`, `examples/multistart_robust_fit.rst` and `advanced/cma_es_escape.rst` ("3 parameters" now says physical parameters), `theory/xpcs_basics.rst`, `theory/anti_degeneracy.rst` (the table listed `constant`/`auto` for the static modes), `examples/basic_homodyne.rst` and the deprecation message in `config/parameter_registry.py`) was corrected. `changelog.rst` history and the unrelated "collapsed to static_isotropic" solver warnings are left as written. `analysis_settings.model_description.per_angle_scaling` and `noise_estimation.model` are read by nothing (`noise_estimation` only appears in the known-section list); left in place. `initial_parameters.per_angle_scaling` is a different, live key. |
| B6 phi-filtering trio | **Defer to its own spec** | 1,558 lines across three modules; the loader runs both `XPCSDataFilter` and the legacy `PhiAngleFilter`, and the NPZ cache hashes the filter config, so consolidation can invalidate caches and needs parity data. Not touched. |
| B7 parallel heterodyne stacks | **Defer to its own spec** | Corrected paths: `optimization/nlsq/heterodyne_config.py` (1,396 lines), `optimization/nlsq/heterodyne_memory.py` (323), `config/heterodyne_parameter_manager.py` (877); 2,596 lines, live (the engine route and adapter import `heterodyne_config`). |
| B8 `heterodyne_views.py` | **Keep** | 109 lines, documented with examples in three guides, ~20 test references. |
| B9 `compute_g1_reference` / `compute_g1_sample` | **Delete** (implementations and the two stateful forwarders) | Independent 1-D formula that the docstring says "does not represent the two-time integral physics"; no caller outside the two stateful forwarders, no test, no prose mention; both methods did appear in the API reference through the `HeterodyneModel` autoclass `:members:` entry. A smoke call on `main` ran fine, so this removes working but unused public methods. CHANGELOG "Removed" entry added. |
| B10 `jax_backend.get_device_info` | **Delete**, plus its `__all__` entry | Zero callers in source, tests or docs; it reported `jax.devices()`, the default backend and the device count, plus constant entries (`fallback_active: False`, "optimal (native JAX)"); the constants are what remained after the numpy fallback was removed (`1f93975`). |

Follow-ups found by the review loop, outside the Tier B rulings (not changed here): the optimization-layer `optimization.angle_filtering` block that all four templates describe as a working second filter is never consumed by the fit path (the accessor has no callers; the loader's separate legacy `optimization_config.angle_filtering` path is a different key); and the laminar_flow and two_component template descriptions of the 85-95 degree window as "diffusion only" ignore the cosine projection of the shear/velocity phase that is still nonzero at the window edges. Each needs its own small change.
Retained on purpose: `MemoryStats.swap_usage_gb` is a public dataclass field. Its only in-package reader was the removed pressure snapshot, so it is now populated (one `psutil.swap_memory()` per stats update) and unread inside the package; dropping it would be a separate API change.
Open: B4 (wire or remove the validators), B6 and B7 (own specs), and whether
`generate_quality_reports` should be wired to `--plot-experimental-data` or removed. Not checkable
from this repo: whether any outside caller reuses a `DataQualityController` (the B2 cache's only way to hit).
