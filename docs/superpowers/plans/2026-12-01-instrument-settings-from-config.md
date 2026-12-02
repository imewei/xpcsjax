# Instrument settings come from the configuration only — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline). Steps use checkbox syntax.

**Goal:** `dt`, `start_frame`, `end_frame`, `frame_step`, `time_unit`, `wavevector_q` and (laminar_flow only)
`stator_rotor_gap` are read from the configuration and nowhere else. Missing, empty or invalid is an error that
names the key. No code supplies, derives or clamps them.

**Spec (approved by the owner 2026-12-01, PR #116):**
`docs/superpowers/specs/2026-12-01-instrument-settings-from-config-design.md` (14-point rule; questions 1-12
as recommended; Q13 yes; Q14 exact equality for `dt`, cache included). The rule is binding: a test is changed to
fit the rule, never the rule to keep a test.

**Review input:** Codex reviews of the design (five rounds) and the inventories under
`.superpowers/sdd/config-instrument-settings/`. Line numbers there are stale; sites are re-found by grep.

## Global constraints

- Golden baselines unchanged: `tests/parity/_golden/*`, `tests/characterization/fixtures/baselines/heterodyne_residuals.json`
  (`rtol=1e-10`). A baseline that moves is a bug in this work.
- Functions that take explicit values or a ready-made model keep working (rule 1).
- A gap given outside `laminar_flow` is ignored. `sample_detector_distance` is never a substitute.
  `XPCSJAX_VALIDATE_CONFIG=false` does not skip these checks.
- Line width 100, ruff, mypy `xpcsjax` clean. No `graphify-out` commits.

## Checker API (new module `xpcsjax/config/instrument_settings.py`)

```python
@dataclass(frozen=True)
class InstrumentSettings:
    dt: float; start_frame: int; end_frame: int; q: float        # q = configured wavevector_q
    gap: float | None                                            # None outside laminar_flow
    frame_step: int = 1; time_unit: str = "seconds"
    @property
    def n_frames(self) -> int: ...                               # end - start + 1

class InstrumentSettingsError(ValueError):                       # one error, every problem listed
    missing: tuple[str, ...]; invalid: tuple[str, ...]; structural: tuple[str, ...]

def instrument_problems(config, analysis_mode=None) -> tuple[missing, invalid, structural]
def require_instrument_settings(config, analysis_mode=None) -> InstrumentSettings
```

`config` is a `ConfigManager` (uses `.config`), a mapping, or parsed JSON (a mapping). Effective mode: the
argument, else `config["analysis_mode"]` normalised (`heterodyne`/`two-component` -> `two_component`,
`static` -> `static_anisotropic`). Rules enforced: presence and type; `dt` finite > 0; `start_frame` int >= 1;
`end_frame` int > `start_frame` (so `-1` is rejected as non-physical); `frame_step == 1`; `time_unit == "seconds"`;
`wavevector_q` finite > 0; gap finite > 0 and required only for `laminar_flow`; old key locations rejected with
the correct key named. File extent (an `end_frame` beyond the file) is checked at the HDF5/cache boundary.
`bool` is never accepted as a number.

## Key-path table

| Setting | The one accepted key | Old locations (error naming the accepted key) |
|---|---|---|
| dt | `analyzer_parameters.dt` | `experimental_data.dt`, root `dt`, root `temporal.dt`, `analyzer_parameters.temporal.dt` |
| start_frame | `analyzer_parameters.start_frame` | root `temporal.t_start`, `analyzer_parameters.temporal.start_frame` |
| end_frame | `analyzer_parameters.end_frame` | `temporal.time_length`, `analyzer_parameters.temporal.end_frame` |
| frame_step, time_unit | `analyzer_parameters.frame_step`, `.time_unit` | `analyzer_parameters.temporal.*` |
| wavevector_q | `analyzer_parameters.scattering.wavevector_q` | root `scattering.wavevector_q`, `analyzer_parameters.wavevector_q` |
| stator_rotor_gap | `analyzer_parameters.geometry.stator_rotor_gap` | `experimental_data.geometry.stator_rotor_gap`, root `geometry.stator_rotor_gap`; `sample_detector_distance` is ignored |

A root `scattering` section may still carry other keys (e.g. `phi_angles`); only `wavevector_q` in an old
place is an error.

## Producers to remove (enumerated by grep at f87f647; the family list is the contract)

- **config:** `config/manager.py` parse-fallback `_get_default_config` (dt 0.1, 1, -1); `_validate_config` /
  `_log_key_config_values` / `_log_unusual_settings` read the settings with defaults and are env-gated.
- **data:** `data/xpcs_loader.py` (flat conversion, cache-name 1/8000, q 0.0054 default, frame slicing with `-1` =
  all and clamping, `dt` 1.0 reads, direct-NPZ path skipping q selection); `data/npz_cache.py` (q 0.0054
  lookups, "same as current" when absent, `dt` 1.0, inferred frame fields, absolute `1e-12` dt comparison,
  mean `actual_wavevector_q`); `data/config.py` (`apply_config_defaults` step/unit defaults, schema defaults 1/1000);
  `data/validators.py::validate_frame_range` (`-1` accepted); `data/validation.py`, `data/preprocessing.py`,
  `data/quality_controller.py` (row-q and dt checks); `data/hdf5_readers.py` (selection by first entry, finite mask).
- **core:** `core/homodyne_model.py` and `core/physics_factors.py` (`temporal` fallbacks, `create_physics_factors_from_config_dict`),
  `core/heterodyne_model_stateful.py` (root `temporal`/`scattering`, `time_length`, 1.0/0.01 defaults, `sync_time_axis`),
  `core/heterodyne_model.py:184,300` (`dt` derived / 1.0), `core/physics_utils.py` (grid-spacing floor stays; documented).
- **optimization:** `nlsq/core.py` (`_normalize_data_to_object` L order and 2,000,000, dt from `experimental_data`; CMA-ES
  `q_list[0]` / 0.01 / dt twice / L again with the factory call omitting L); `nlsq/adapter.py`, `nlsq/wrapper.py`
  (`q`/`L` 1.0 defaults, `dt` derived or 0.001); `strategies/out_of_core.py` (root dt, 0.001);
  `strategies/residual.py`, `residual_jit.py` (`dt = 0.001`); `nlsq/__init__.py` (`sync_time_axis`, mode-from-`config.config`).
- **viz/service/cli/gui:** `viz/nlsq_plots.py` (`temporal`, `float(L)`), `service/fit_quality.py`, `service/plots.py`,
  `service/config.py` (validator), `cli/plot_families/simulated.py` (0.01 / 1.0), `cli/config_template.py` (literal
  substitution of `0.0237`, `0.1`, end_frame; builder defaults), `cli/config_generator.py`, `gui/views/config_dialogs.py`.
- **templates:** four YAML templates ship blank values with comments; the `two_component` gap comment is fixed.

## Tasks (each ends green and committed)

### Task 1: the checker
**Files:** create `xpcsjax/config/instrument_settings.py`; export from `xpcsjax/config/__init__.py`;
test `tests/config/test_instrument_settings.py`.
- [ ] Failing tests: valid laminar / static / two_component configs; every missing key named in one error;
  `end_frame: -1`, `0`, bool, NaN, non-int frame, `frame_step: 2`, `time_unit: "ms"`; gap required for
  `laminar_flow` only and ignored elsewhere; each old key location rejected naming the new key; a `ConfigManager`, a
  mapping and a JSON-parsed mapping behave identically; `sample_detector_distance` never substitutes.
- [ ] Implement `InstrumentSettings`, `InstrumentSettingsError`, `instrument_problems`, `require_instrument_settings`.
- [ ] Commit `feat(config): add the instrument settings checker`.

### Task 2: config layer and drafts
**Files:** `config/manager.py`, `config/templates/*.yaml`, `data/config.py`, `data/validators.py`, `service/config.py`,
`cli/config_template.py`, `cli/config_generator.py`; tests under `tests/config`, `tests/cli`, `tests/service`.
- [ ] `_get_default_config` carries no instrument values; `_validate_config` logs without defaulting.
- [ ] Templates blank (empty values, comments keep the meaning and the unit); the `two_component` gap comment fixed.
- [ ] `apply_config_defaults` and the schema validator stop supplying settings; `validate_frame_range` rejects `-1`.
- [ ] `validate_config_file` and the service validator return three outcomes (valid / incomplete / invalid);
  `--validate` exits 0 with `incomplete` and the blanks on stdout, non-zero for invalid (Q13).
- [ ] The config template builder asks for the values (no literal-dependent substitution); the generator and
  GUI dialogs collect `start_frame` and `end_frame` (blankable), `frame_step`, `time_unit` and the laminar gap.
- [ ] Migrate the affected tests. Commit `feat(config)!: instrument settings have no defaults`.

### Task 3: loader, cache and q selection
**Files:** `data/xpcs_loader.py`, `data/npz_cache.py`, `data/hdf5_readers.py`, `data/preprocessing.py`,
`data/quality_controller.py`, `data/validation.py`, `service/data.py`; tests under `tests/data`.
- [ ] `XPCSDataLoader.__init__` calls `require_instrument_settings`; every loader read of the seven settings uses it.
- [ ] Frame range from the settings; an `end_frame` beyond the file is an error, not clamped.
- [ ] q chosen once (`_select_optimal_wavevector`): closest finite candidate to the configured q, first on a tie,
  no distance limit, difference reported; carried with requested q, selected q and applied frame bounds in the
  data dict and cache metadata; a loaded dict used under another configuration is rejected.
- [ ] Cache: managed vs plain classified by the loader's own load context; applied window must equal the configured
  window and match the matrix shape; stale or incomplete managed caches rebuilt from the configured HDF5, else
  error; `dt` compared by exact equality; plain NPZ needs the exact frame count; no q 0.0054 / dt 1.0 defaults.
- [ ] Commit `feat(data)!: the loader reads instrument settings from the configuration only`.

### Task 4: models, plots, service
**Files:** `core/homodyne_model.py`, `core/physics_factors.py`, `core/heterodyne_model_stateful.py`,
`core/heterodyne_model.py`, `viz/nlsq_plots.py`, `service/fit_quality.py`, `service/plots.py`,
`cli/plot_families/simulated.py`, `cli/plot_families/postfit.py`; tests.
- [ ] Model constructors from configuration call the checker; the `temporal` / root `scattering` fallbacks go.
- [ ] `dt=None` raises where a kernel or residual needs it (Q2); explicit-value APIs keep working.
- [ ] Plot and simulated-CLI checks sit outside the outer exception handlers; an invalid setting exits non-zero.
- [ ] Commit `feat(core)!: models take instrument settings from the configuration`.

### Task 5: fit entry points and optimizer defaults
**Files:** `optimization/nlsq/core.py`, `__init__.py`, `adapter.py`, `wrapper.py`, `strategies/out_of_core.py`,
`strategies/residual.py`, `strategies/residual_jit.py`; tests under `tests/optimization`.
- [ ] The check and the data-versus-config comparison (exact equality; q against the selected q; a scalar q next to
  a list validated before normalisation) run once at the start of `fit_nlsq`, `fit_nlsq_jax`, `fit_nlsq_cmaes`,
  `fit_nlsq_multistart`, before any solver is chosen; mapping dispatch included.
- [ ] No `dt`, `q` or `L` default or derived value remains in the adapter, wrapper, out-of-core, residual paths.
- [ ] CMA-ES reads q, dt, L from the settings once (the factory call carries `L`).
- [ ] Commit `feat(nlsq)!: the fit entry points require instrument settings`.

### Task 6: time grid and optional gap
**Files:** `core/heterodyne_model_stateful.py::sync_time_axis`, `nlsq/__init__.py`, `core/models.py`,
`core/physics_nlsq.py`, `core/physics_factors.py`, adapter cache key/factory, wrapper, strategies, residual classes,
`optimization/nlsq/fit_computation.py`, `viz/nlsq_plots.py`, `data`/heterodyne stratified data; tests.
- [ ] `sync_time_axis` compares coordinates (both axes), tolerates only the loader-zero-origin / model-dt-origin
  offset of exactly one `dt`, rejects other mismatches; callers with no axes use the configured grid.
- [ ] `L: float | None` end to end; `None` only in modes without shear; plot metadata omits the gap outside
  `laminar_flow` and readers tolerate its absence.
- [ ] Commit `feat(core)!: reconcile the time grid and make the gap optional outside laminar_flow`.

### Task 7: tests, docs, changelog
- [ ] Remaining test fixtures get the settings (never a relaxed rule); a test per fallback site and per
  deprecated alias at the consuming boundary; an end-to-end blank-draft fit listing every missing setting.
- [ ] `CHANGELOG.md` (breaking: key moves and removed defaults), `docs/source` pages for configuration and the
  loader, `CLAUDE.md` statements about defaults.
- [ ] Commit `docs: instrument settings from the configuration only`.

## Review Focus

- A configuration with only some settings (each missing in turn) fails on every entry point, not only the first.
- A data dict or cache loaded under one configuration, used under another.
- `end_frame` beyond the file, and a frame window moved without changing the frame count.
- `dt` that differs in the last bit between config and data (exact equality).
- A non-laminar fit with no gap through every route (adapter, wrapper, out-of-core, plots, persistence).
- The heterodyne model on a loader-zero-origin grid (the normal input must pass `sync_time_axis`).


## PR split (decided during execution)

This is a breaking change, so it ships as two PRs.

- **PR 1 (this branch):** Task 1 (checker), Task 2 (config, templates, validate, generator,
  model/physics-factor/plot entry points, pulled forward so the suite stays green) and
  Task 3 (loader, cache, q selection).
- **PR 2 (not started):** Task 4 leftovers (`service/fit_quality.py`, `service/plots.py`,
  `cli/plot_families/simulated.py`, GUI `config_dialogs.py`), Task 5 (`sync_time_axis`,
  fit entry points and dispatch ahead of solver choice), Task 6 (provenance: requested q,
  selected q, applied frames) and the remaining docs.
