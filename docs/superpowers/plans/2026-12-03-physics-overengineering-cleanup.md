# Physics Over-Engineering Cleanup Implementation Plan (rev 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Delete verified-dead or duplicated code around the diffusion, homodyne and heterodyne physics paths (Tier A of the spec) without changing any fit result.

**Architecture:** Deletion only. Each task re-proves "no production caller" with a grep that includes `__all__`, lazy-export maps, `pyproject.toml` and `docs/`, deletes the code with the tests/docs that only pin it, then gates on targeted tests, the goldens, ruff, mypy and (when docs change) `make docs`. One commit per task. Tier B items are not in this plan.

**Tech Stack:** Python 3.12, JAX, pytest, ruff, mypy, uv, make, Sphinx.

**Spec:** `docs/superpowers/specs/2026-12-03-physics-overengineering-cleanup-design.md` (baseline `main` @ `bfb1ef3`). Line numbers below were re-checked against that baseline by two reviewers; still re-grep before every delete.

## Global Constraints

- Per-task iteration: `uv run pytest <files> -x -q`, one pytest process at a time. Task 8 is the single exception (full gates, run alone, workers capped: `PYTEST_XDIST_AUTO_NUM_WORKERS=6`).
- Never loosen or regenerate `tests/parity/_golden/`; a moved golden means the code was live: revert and re-classify.
- `ruff` line-length 100, rules `E,F,W,I,B,UP,N`; format only touched files. After deleting code, remove imports it leaves unused (ruff `F401`).
- No new public symbols, options or abstractions. "Public" = re-exported at a package root (`xpcsjax/__init__.py`, `xpcsjax.core/config/data/viz/__init__`) OR documented under `docs/source/`. Public items are Tier B.
- Only `git rm`/edit the listed targets. No `git stash/reset/checkout` in a shared tree.
- Conventional commits, no AI attribution. `docs/superpowers/` is gitignored: `git add -f` the spec and plan in the final docs-only commit (Task 8).

## Review Focus

- A deleted symbol is still named in `__all__` (module-level), `pyproject.toml` (mypy overrides), `docs/source/**` (`py:module`, `:func:` links, examples) or a docstring: each task's Step 1 greps all of these.
- A test file mixes tests of dead and live code: delete only the dead cases and re-point live ones (Task 2); never delete a file that other tests import fixtures from (`tests/optimization/test_heterodyne_return_shape.py`).
- Template edits keep live keys (`quality_control.enabled`) and still parse and load for all four modes (Task 5).
- Loader signature change keeps the `_diagonal_corrected` skip-marker behaviour (Task 6).
- A deleted function's decorator and leading comment go with it, and a surviving neighbour never inherits a stray decorator (Tasks 1, 3).
- Goldens: the default `tests/parity` run is structural plus fixed-residual; the end-to-end value compare only runs with `XPCSJAX_RUN_ENGINE_PARITY=1` (Task 8).

## Shared verification commands

```bash
# G(symbol): production/doc/config references outside the symbol's own definition lines
rg -n --no-heading 'SYMBOL' xpcsjax docs/source pyproject.toml Makefile
# T(symbol): tests mentioning it
rg -n --no-heading 'SYMBOL' tests
# Gate
uv run ruff check <touched .py> && uv run ruff format --check <touched .py>
uv run pytest tests/parity/test_homodyne_engine_preservation.py -x -q
uv run mypy xpcsjax
make docs          # only when a task touched docs/source (sphinx -W)
```

---

### Task 1: Heterodyne dead helpers (A1)

**Files:**
- Modify: `xpcsjax/core/heterodyne_physics_utils.py:262-283` (delete `@jax.jit` + `safe_sinc`) and the module-docstring passage at `:17-18` (keep the closing `"""` at :19) that contrasts it with the homodyne one
- Modify: `xpcsjax/core/math_primitives.py:14-17` (docstring that cites it)
- Modify: `xpcsjax/core/heterodyne_jax_backend.py:45-121` (delete both complete decorated definitions, `@jax.jit` at :45 and :85 included; keep `compute_c2_heterodyne` at :124 and drop imports left unused)
- Modify: `xpcsjax/core/heterodyne_models.py:302` (`DEFAULT_MODEL`)
- Modify: `xpcsjax/optimization/nlsq/heterodyne_core.py:4113,4157` (`fourier_extras`)
- Delete: `tests/core/test_heterodyne_integral_kernels.py` (tests only the two deleted integral helpers); remove any test importing `DEFAULT_MODEL` or heterodyne `safe_sinc`

**Interfaces:** Consumes nothing; produces nothing. Homodyne `physics_utils.safe_sinc` stays (live at `physics_nlsq.py:321`).

- [ ] **Step 1: Re-prove no references** with G for `safe_sinc` (heterodyne copy only), `compute_velocity_integral_matrix|compute_transport_integral_matrix`, `DEFAULT_MODEL`, `fourier_extras`. Expected: definitions, docstrings and the `**fourier_extras` expansion only.
- [ ] **Step 2: Delete the code and fix the two docstrings** so no reference to the removed function remains.
- [ ] **Step 3: Delete the dead tests** (T first).
- [ ] **Step 4: Gate:** `uv run pytest tests/core tests/heterodyne -x -q` + Shared Gate.
- [ ] **Step 5: Commit** `refactor(core): remove unused heterodyne helpers and empty fourier extras`.

### Task 2: Test-only optimization modules (A3)

**Files:**
- Delete: `xpcsjax/optimization/nlsq/jacobian.py` (`compute_jacobian_condition_number`, `analyze_parameter_sensitivity`, `estimate_gradient_noise`), `xpcsjax/optimization/numerical_validation.py`, `xpcsjax/optimization/batch_statistics.py`
- Keep: `heterodyne_views.py` (documented API: Tier B8) and `parameter_utils.compute_jacobian_stats` (live, exported at `nlsq/__init__.py:256,443`)
- Modify: `pyproject.toml:335` (remove `"xpcsjax.optimization.numerical_validation"` from the mypy override list); `docs/source/api/modules.rst` (the `py:module` entries for the three deleted modules only, ~:136,:198,:262; KEEP `:194` `heterodyne_views`); `docs/source/development/testing.rst:119`, `docs/source/**/nlsq_integration.rst:282`, `parameter_utils.py:751` and the comment at `wrapper.py:4330` wherever they name a deleted module. Do NOT touch `heterodyne_core.py:955,1025` (they cite the kept `heterodyne_views`)
- Test: delete `tests/optimization/test_jacobian.py` cases for the three deleted functions (keep/re-point any case that calls `compute_jacobian_stats` to import it from `xpcsjax.optimization.nlsq.parameter_utils`); in `tests/optimization/test_nlsq_support_modules.py` re-point `:87-127` (`compute_jacobian_stats`) to `parameter_utils` and delete only the dead-helper cases (~`:129-182`); in `tests/optimization/test_recovery_and_numerical.py` delete only the `numerical_validation` cases. Do NOT delete `tests/optimization/test_heterodyne_return_shape.py` (its fixtures are imported by `tests/parity/test_defense_layers.py` and `test_mode_taxonomy.py`).

**Interfaces:** Consumes nothing; produces nothing.

- [ ] **Step 1: Re-prove:** `rg -n 'nlsq\.jacobian|from \.jacobian|jacobian as jac|numerical_validation|NumericalValidator|batch_statistics|BatchStatistics' xpcsjax docs/source pyproject.toml tests`. Expected: only the files listed above. If `recovery_strategies.py` or any other production module imports one of them, move that module to Tier B.
- [ ] **Step 2: Re-point the live-function tests first,** run `uv run pytest tests/optimization/test_jacobian.py tests/optimization/test_nlsq_support_modules.py -x -q` (PASS), then `git rm` the three modules and delete the dead cases.
- [ ] **Step 3: Remove doc/pyproject/comment references.**
- [ ] **Step 4: Gate:** `uv run pytest tests/optimization tests/parity -x -q`, `uv run python -c "import xpcsjax.optimization, xpcsjax.optimization.nlsq"`, `make docs`, Shared Gate.
- [ ] **Step 5: Commit** `refactor(optimization): remove modules with no production callers`.

### Task 3: Unused validators and benchmark helpers (A4)

**Files:**
- Modify: `xpcsjax/config/parameter_registry.py:777-817` (`validate_param_values`; keep `expand_initial_values` starting at :819, and the blank line at :818) and `xpcsjax/config/parameter_space.py:285-333` (`validate_values`)
- Modify: `xpcsjax/config/heterodyne_physics_validators.py:419-end` (`validate_time_integral_safety`, `validate_correlation_inputs`) and its module docstring bullets (`:17-19`); update `xpcsjax/config/__init__.py` only if either name is re-exported there
- Modify: `xpcsjax/core/jax_backend.py`: delete from the comment at `:1277` (so the `@log_performance` decorator at `:1278` goes with its function) through `:1486` (`vectorized_g2_computation`, `batch_chi_squared`, `validate_backend`), and `:1513-1541` (`get_performance_summary` + `_get_performance_recommendations`, each with its decorator/leading comment). Delete the module-level `_vmap_g2_scaled`/`_vmap_chi_squared` (`:1265-1274`) only if G shows no other user. In `__all__` delete the four entries at `:1557`, `:1558`, `:1559`, `:1561` individually and keep `"get_device_info"` (`:1560`) and the function (`:1489-1510`) untouched.
- Test: `tests/config/test_heterodyne_physics_validators.py`: delete the six complete test functions at `:73-109` (both `def` lines included) and the now-unused imports `validate_correlation_inputs` (:13), `validate_time_integral_safety` (:16) and `import numpy as np` (:9); also the matching cases in `tests/core/test_jax_backend.py` (~`:383`)

**Interfaces:** Consumes nothing; produces nothing. `xpcsjax.core.__init__` does not export these names (checked), so no package-root change.

- [ ] **Step 1: Re-prove with G** for each of the nine names, including `docs/source` and every `__all__`. Expected: definition, `__all__` entry, docstring example, tests only.
- [ ] **Step 2: Delete the functions, the `__all__` entries and now-unused imports.**
- [ ] **Step 3: Delete the test cases that call only the removed functions.**
- [ ] **Step 4: Gate:** `uv run pytest tests/config tests/core -x -q`, `uv run python -c "import xpcsjax.config, xpcsjax.core, xpcsjax.core.jax_backend"`, Shared Gate (ruff `F822` proves `__all__` is clean).
- [ ] **Step 5: Commit** `refactor(config): remove unused bounds, correlation and batch helpers`.

### Task 4: Dead gradient-monitor response API (A5)

**Files:**
- Modify: `xpcsjax/optimization/nlsq/gradient_monitor.py:200-202` (the complete `if status == "COLLAPSE_DETECTED":` branch of the class docstring example, so no dangling `if` remains) and `:409-463` (`get_response`, `compute_reset_params`, through its `return reset_params`). Keep `check`, `reset()` (live; called at `anti_degeneracy_controller.py:885`), `best_params`/`best_loss` and the stored/validated `response` config value
- Modify: `docs/source/theory/anti_degeneracy.rst:231-235` (link to the removed method)
- Test: `tests/optimization/test_gradient_monitor.py:153-174` (`get_response`/`compute_reset_params` cases). Keep `test_reset_clears_state` and the best-parameter tracking tests (`:118-128`)

**Interfaces:** Consumes nothing; produces nothing.

- [ ] **Step 1: Re-prove with G** for `get_response|compute_reset_params` across `xpcsjax`, `docs/source`, `tests`.
- [ ] **Step 2: Delete the two methods, the docstring example, the doc link; leave all state fields.**
- [ ] **Step 3: Delete only the response/reset test cases.**
- [ ] **Step 4: Gate:** `uv run pytest tests/optimization/test_gradient_monitor.py tests/optimization/test_gradient_collapse_callback.py tests/optimization/test_layer_gate_wiring.py -x -q`, `make docs`, Shared Gate. (The default golden only checks that the L4 diagnostics block exists; the removed methods have no production caller, so the callback and monitor tests are the behavioural check, and Task 8's forced golden is the numeric one.)
- [ ] **Step 5: Commit** `refactor(nlsq): remove unused gradient-monitor reset and response helpers`.

### Task 5: Unread QC template keys (A6)

**Files:**
- Modify: the four `xpcsjax/config/templates/xpcsjax_{laminar_flow,static_anisotropic,static_isotropic,two_component}.yaml`: remove the whole `phi_filtering.quality_control:` mapping (`min_angles_required`, `max_angle_spread`, `validate_coverage`, `require_orthogonal_angles`; laminar_flow ~`:151-160`, plus the comment at `:128` that names `require_orthogonal_angles`), and the `quality_control.angle_quality` and `quality_control.multi_angle_validation` blocks (laminar_flow ~`:786-795`). KEEP `quality_control:` with `enabled:` in all four (live final-stage QC)
- Create: `tests/config/test_template_keys_are_read.py`

**Interfaces:** Produces `test_removed_qc_keys_absent_from_templates` and `test_templates_load_through_config_manager`.

- [ ] **Step 1: Write the failing tests.** `test_removed_qc_keys_absent_from_templates`: parametrize the four template paths, `yaml.safe_load`, recursively assert none of `min_angles_required`, `max_angle_spread`, `validate_coverage`, `require_orthogonal_angles`, `angle_quality`, `multi_angle_validation` appears as a key, and that `phi_filtering` has no `quality_control` key. `test_templates_load_through_config_manager`: `ConfigManager(config_override=<parsed dict>)` constructs for each, and `parsed["quality_control"]["enabled"]` keeps its shipped value: `True` for `laminar_flow` and `two_component`, `False` for `static_isotropic` and `static_anisotropic`.
- [ ] **Step 2: Run** `uv run pytest tests/config/test_template_keys_are_read.py -v`. Expected: first test FAILS for all four.
- [ ] **Step 3: Edit the four templates;** re-confirm no Python reader: `rg -n 'min_angles_required|max_angle_spread|validate_coverage|require_orthogonal_angles|angle_quality|multi_angle_validation' xpcsjax --glob '*.py'`.
- [ ] **Step 4: Gate:** `uv run pytest tests/config tests/cli -x -q`.
- [ ] **Step 5: Commit** `fix(config): drop template QC keys that no code reads`.

### Task 6: Duplicate diagonal-correction code (A7)

**Files:**
- Modify: `xpcsjax/data/xpcs_loader.py:117-139` (`_maybe_apply_mandatory_diagonal_correction`: remove the unused `fallback_correct_diagonal_batch` parameter), `:957` (call site: pass only `data`), `:1139-1236` (both complete methods, `_correct_diagonal_batch` and `_correct_diagonal_batch_jax`, ending at the `return correct_all(c2_matrices)` on :1236; the next method starts at :1238; the `:1165` self-call is part of the same deletion set; drop imports left unused)
- Modify: `xpcsjax/data/preprocessing.py:538-651` (keep the `@log_performance(threshold=0.3)` at :653 with `_normalize_data` at :654) (private basic/statistical/interpolation copies), the stale comment at `:520-524`, and the `scipy.stats` import (`:56`) if it becomes unused. Keep the dispatch to `core/diagonal_correction.py` and the `_diagonal_corrected` marker
- Test: delete `tests/data/test_preprocessing_diagonal_dtype.py:53` (direct private-method case); keep `tests/property/test_diagonal_correction.py` and `tests/data/test_debug_audit_2026_07_23_diagonal_skip.py`

**Interfaces:** Consumes `apply_diagonal_correction_batch` (`core/diagonal_correction.py`). Produces `_maybe_apply_mandatory_diagonal_correction(data: dict[str, Any]) -> dict[str, Any]`.

- [ ] **Step 1: Re-prove the deletion set.** G for `_correct_diagonal_batch`, `_correct_diagonal_batch_jax` and each private preprocessing correction. A caller inside the deletion set (the `:957` pass-through, the `:1165` self-call) does not keep a method alive; any caller outside the set does.
- [ ] **Step 2: Write the failing test** `test_mandatory_correction_has_only_data_param` in `tests/data/test_debug_audit_2026_07_23_diagonal_skip.py`: `assert tuple(inspect.signature(_maybe_apply_mandatory_diagonal_correction).parameters) == ("data",)`, and with `_diagonal_corrected=True` the returned `c2_exp` is the same object. Run it: expected FAIL on the signature.
- [ ] **Step 3: Delete the code and update the call site.**
- [ ] **Step 4: Gate:** `uv run pytest tests/data tests/property/test_diagonal_correction.py tests/parity -x -q`, Shared Gate.
- [ ] **Step 5: Commit** `refactor(data): drop duplicate diagonal-correction implementations`.

(Dropped: tightening `static_ref`/`static_both` in `heterodyne_config.py` (`NLSQConfig.validate()` is not on the production path and `core/models.py:702` already rejects them); and the duplicate failed-fit rewrite in `service/fit_quality.py` (A9: its own comment marks it as a deliberate defensive guard, only ~8 lines).)

### Task 7: Optional trapezoid prefix-sum reuse

**Files:**
- Modify (only if bit-identical): `xpcsjax/core/physics_utils.py:234-236` (inline midpoint/cumsum/leading-zero inside `create_time_integral_matrix`) to call the same-module `trapezoid_cumsum` (`:262-290`). No import from `jax_backend`

**Interfaces:** Consumes `trapezoid_cumsum(values) -> jnp.ndarray` (same module).

- [ ] **Step 1: Compare old and new on representative finite arrays (n=1, n=2, n=1000, mixed scales) with exact array equality, for the matrix and its gradient.** If any element differs, STOP and skip (record "skipped: not bit-identical").
- [ ] **Step 2: Replace the duplicate lines.**
- [ ] **Step 3: Gate:** `uv run pytest tests/core tests/parity -x -q`; goldens must pass unregenerated.
- [ ] **Step 4: Commit** `refactor(core): reuse the shared trapezoid prefix-sum helper`.

### Task 8: Final gates, graph, docs commit

**Files:**
- Modify: `docs/superpowers/specs/2026-12-03-physics-overengineering-cleanup-design.md` (per-task outcome, skipped items, net lines via `git diff --shortstat bfb1ef3..HEAD`)

**Interfaces:** Consumes Tasks 1-7.

- [ ] **Step 1: Import smoke:** `uv run python -c "import xpcsjax, xpcsjax.core, xpcsjax.config, xpcsjax.data, xpcsjax.viz, xpcsjax.optimization.nlsq, xpcsjax.service, xpcsjax.cli.main"`.
- [ ] **Step 2: Full gates, alone:** `PYTEST_XDIST_AUTO_NUM_WORKERS=6 make verify`, `uv run mypy xpcsjax`, `make docs`. If the single smoke failure seen on `bfb1ef3` (an `F` at ~27%) recurs, run it alone on `bfb1ef3` first to decide whether it pre-exists.
- [ ] **Step 3: End-to-end golden compare, alone:** `make test-full-local` (sets `XPCSJAX_RUN_CHARACTERIZATION=1 XPCSJAX_RUN_ENGINE_PARITY=1`; ~45 min).
- [ ] **Step 4: `graphify update .`;** commit `chore(graphify): refresh code graph` separately.
- [ ] **Step 5: Update the spec's outcome section, then `git add -f` the spec and this plan and commit** `docs: record physics over-engineering cleanup spec and plan`.
