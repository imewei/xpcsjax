# Instrument settings come from the configuration only

Status: **approved by the owner, 2026-12-01.** The design and the recommendations of questions 1-12 are
accepted. Decisions on the two open questions: question 13 yes (an incomplete draft makes
`--validate` exit 0 and print "incomplete" with the blanks; invalid exits non-zero);
question 14 exact equality (no tolerance). Implementation is its own pull request, and the
merge waits for the owner.
Rule source: owner statements of 2026-11-30 (two rounds, all recommendations accepted).
Inventories: `.superpowers/sdd/config-instrument-settings/inventory-time.md` and
`inventory-q-gap.md`, read at commit 78d7c63 and not re-verified. Line numbers in them
must be re-checked when the plan is written; main has moved since.

## Problem

`dt`, `start_frame`, `end_frame`, `frame_step`, `time_unit`, `scattering.wavevector_q`
and `geometry.stator_rotor_gap` describe the experiment. Today many places invent,
derive, clamp or default them (0.1 s, 1.0 s, 0.001 s, q 0.0054 / 0.01 / 0.0237, a gap of
2,000,000, `end_frame -1` meaning "all", dt derived from `t1`). A wrong guess gives wrong
physics factors, and can pass without an error. Some fallbacks warn; nothing in the fit
can tell the guess from the truth.

## Rule (approved)

1. Each value is read from the configuration. Missing, empty or invalid is an error that
   names the key. No built-in value anywhere, fallback configs and builder prompts
   included. Functions that take explicit values or a ready-made model keep working.
2. A value passed with the data that differs from the configuration is an error.
3. The four templates leave the values empty.
4. Every mode, `two_component` too, evaluates at the data-file q entry closest to the
   configured `wavevector_q`. The retained data rows stay as today.
5. The frame range comes from the configuration. `end_frame: -1` is rejected as
   non-physical. An `end_frame` beyond the file is an error, not clamped.
6. `frame_step` and `time_unit` are required. Anything but `1` and `"seconds"` is rejected.
7. `stator_rotor_gap` is required for `laminar_flow` only. Shared code works without it in
   other modes, with no substitute number. The `two_component` template comment is fixed.
8. A Python mapping or JSON counts as configuration and gets the same checks.
9. A cache missing `dt`, `q` or the frame range is rebuilt from the HDF5 file, else it is
   an error. A plain NPZ is accepted only if its frame count equals
   `end_frame - start_frame + 1`.
10. Old key locations (`temporal.*`, root `scattering.wavevector_q`,
    `experimental_data.geometry.stator_rotor_gap` and similar) are no longer read. Using
    one is an error naming the correct key.
11. The interactive builder keeps asking. The GUI and the CLI generator may save a draft
    with blanks. A fit on such a draft fails and lists every missing setting.
12. Closest `q`: no distance limit, report the chosen value and the difference, first
    entry on a tie, keep using it even if filtering removes its row.
13. `sample_detector_distance` stops being a substitute for the gap.
    `XPCSJAX_VALIDATE_CONFIG=false` does not skip these checks. A gap given outside
    `laminar_flow` is ignored.
14. Existing tests are updated to fit the rule. The rule is never relaxed to keep a test.

## Design

Review by Codex (2026-12-01, `codex/review-settings-design.md`) found that the first
draft's single check point missed several entry points. This section is the corrected
design. Code references are at main f87f647 and must be re-checked when the plan is written.

### The checker

One pure function, `require_instrument_settings(config, analysis_mode) -> InstrumentSettings`
(frozen dataclass: `dt`, `start_frame`, `end_frame`, `q_configured`, `gap | None`), in
`xpcsjax/config/`. It accepts a `ConfigManager`, a mapping or parsed JSON. It performs
rules 1, 5 (ordering and positivity only: a frame bound below 1 is rejected, `end_frame: -1` included), 6, 7, 10 and 13, raises one error listing every problem
(missing, invalid and structural kept apart), and resolves the effective analysis mode
first, because the service can override the mode and `HomodyneModel` lets legacy
`analysis_settings` win over `analysis_mode`. The actual file extent (rule 5, "beyond the
file") is checked at the HDF5, cache and NPZ boundary, not here.

It is not called from the `ConfigManager` constructor, which stays lenient for blank drafts.

### Where it is called

Before any solver is chosen, not inside a branch of one:

- `XPCSDataLoader.__init__` (`load_xpcs_data` and the service `load_dataset` reach it).
- Every fit entry that takes configuration: `fit_nlsq` (config object and mapping; it
  reads the mode only from `config.config` today and the heterodyne branch assumes that
  attribute), `fit_nlsq_jax`, `fit_nlsq_cmaes`, `fit_nlsq_multistart`, and the
  config-taking wrapper and adapter paths. `fit_nlsq_jax` dispatches the global solvers
  before normalising the data, so the check and the data-versus-config comparison move
  ahead of that dispatch. Entries that take explicit values or a ready-made model keep
  working (rule 1).
- The model constructors: `HomodyneModel`, `HeterodyneModel.from_config`,
  `create_physics_factors_from_config_dict`, and `ConfigManager.get_model`, whose
  stateless models the post-fit plots and `service/fit_quality.py` use.
- Post-fit and simulated plot entry points (`cli/plot_families/postfit.py`,
  `simulated.py`, `service/plots.py`, `viz/nlsq_plots.py`), validated before any
  best-effort per-angle handling. Config-only simulation has no measured q and uses the configured q; when the plot
  command also loaded data and forwards it, the simulated plot uses that data's selected q
  under the q-propagation contract.
- `validate_config_file` and the service dictionary validation, which report a blank draft
  as "incomplete" (see "Drafts"). The public `apply_config_defaults` stops supplying
  `frame_step` and `time_unit` defaults and optional schema entries for the seven settings;
  pre-applying them would hide a missing value from the checker.

Plot and simulated-CLI checks sit outside the existing outer exception handlers. Today an
invalid setting there can be logged as a warning with exit status 0 (`simulated.py`,
`plot_dispatch.py`); under rule 1 it is an error with a non-zero status.

### Comparing data with configuration (rule 2)

Done once, at the start of the fit, for: `dt`, `q`, the supplied frame bounds, `frame_step`,
`time_unit`, and `L` in `laminar_flow`. A scalar `q` supplied next to a list is validated
before normalisation overwrites it. Accepted key paths and the legacy aliases (root `dt`,
`experimental_data.dt`, `analyzer_parameters.temporal.*`) are listed in one table in the
plan and checked before the loader can pop keys or supply defaults.

### q provenance (rules 4, 12)

q is chosen once in `_select_optimal_wavevector` and carried as one scalar in the data dict
and in cache metadata. Everything that rebuilds a model at fit time reads that scalar:
the homodyne fit and CMA-ES (both take `q_list[0]` today), heterodyne factor
construction, fit-quality, plots and persisted plot metadata. The comparison in rule 2 uses
the loader or cache metadata as the trusted expected value. For caller-supplied rows with
no metadata, see questions 8 and 9.

Notes on main today (not proposed behaviour): APS-U retains the selected q to the reader's
match tolerance, so the first row is normally correct for homodyne; APS-old uses a
configurable band (±10 % by default, and expanding to up to ten closest entries when fewer than
five match), and the band can include rows at the selected q; direct NPZ skips selection; `two_component` uses the configured q;
angle filtering re-slices the row values. The selector skips NaN but can return an
infinity from an infinity-only array, so it uses a finite-candidate mask and keeps
candidate order for ties (APS-U processed-bin order).

### Binding loaded data to the configuration that produced it

A data dict or cache loaded under one configuration must not be accepted under another.
Loaded data carries the settings that produced it: requested q, selected q, and the
applied frame bounds. Before any consumer reads the selected q scalar, those are compared
with the configuration in hand. Otherwise a dict loaded for target A and reused with
config B passes against its own selected q, and a frame window moved without changing the
frame count passes unnoticed (relative time axes and row q prove neither). A warm cache
validates both the requested and the selected q metadata. The existing `actual_wavevector_q`
field is a mean over rows and is not the selected q; it is removed from the fit path. Data
with no loader provenance (caller-built dicts) follows questions 8 and 9. Genuinely
list-less data uses the configured q; homodyne's current requirement that a q or list key
exists before normalisation is relaxed for it.

### Caches

Main does not yet classify a cache reliably: the caller tells a direct path from a
discovered one, but both enter the same reader, which treats an archive with no metadata
block as plain even in the discovered branch. The classification therefore moves into the
loader, which knows which branch it is in. Managed cache: it must record the requested and
the chosen q and the requested and the applied frame window. The applied window must equal
the configured window, and the matrix shape must equal the applied window, so a cache that
was clamped when it was written is rejected even when its width matches the requested
count. A stale or incomplete managed cache is rebuilt from its HDF5 source. The HDF5 file
the configuration names is authoritative: main marks a cache stale when the configured
source differs and reloads the newly configured file, and the proposal keeps that. The
cache's own `source_file` (a basename plus a fingerprint) can only confirm the source, not
locate a relocated file. When the configuration names only a managed NPZ, the source is the
HDF5 file recorded in it with a verified fingerprint; with no verifiable source it is an
error, never a fall back to the plain rule. Plain NPZ: exact frame count
`end_frame - start_frame + 1` and valid q candidates. Supplied axes inconsistent with `dt`
are an error, not regenerated. A rebuilt managed cache keeps the reader's current rejection
of legacy object-format files. The `dt` comparison tolerance is question 14.

### Time grid

Main trims the model grid when the data is shorter and extends it when the data is longer;
it never identifies a leading zero by coordinate, and the fit calls it only on a length
mismatch with synthetic indices (`optimization/nlsq/__init__.py:812`). The change:
`sync_time_axis` compares the actual time coordinates, on equal-length grids too. The one
supported case is the existing origin offset: the loader grid starts at `t = 0` and the
configured heterodyne model grid starts at `dt`, so the two sets of coordinates may differ
by a uniform origin offset of exactly one `dt` step and by nothing else. The comparison is made across
that offset on equal-length grids too, so the normal input passes. Any other length,
spacing or origin mismatch is rejected with an error. The residual boundary mask stays as it is. The eager and JIT stratified residual
paths invent `dt = 0.001`; they take the configured `dt`. The near-zero floor that
`physics_utils` infers from grid spacing is not an integration `dt` and is treated
separately so that valid grids behave as today. Numerical parity (the `rtol=1e-10`
baselines) is claimed only for datasets where neither `dt` nor `q` changes under
the rule (either one changing can change the fit); the kernel residual golden stays pinned and covers the mask only, so
reconciliation gets new tests.

The same rule covers the callers that give no time axes: the public heterodyne dispatch
accepts `c2` and `phi` alone and builds the grid from the configuration, so the configured
frame count is checked against both matrix axes and the configured grid is used. Both
supplied axes are validated against the declared shape and the origin and spacing
convention, not only `t1` (the cache compares only a stored `t1`, and only when shapes
match). The service fit-quality and the viz rebuilds, which pass synthetic indices today,
get the same change as the fit. The loader builds its axis with `linspace` and the model
with `arange` times `dt` plus an offset, so the grid comparison is a numerical policy of its
own, distinct from question 14's equality of a setting: a uniform origin offset of one
`dt` across corresponding coordinates, with a tolerance set in the plan.

### The gap outside `laminar_flow` (rule 7)

`L: float | None` end to end, with `None` allowed only in modes without shear. This is wider
than the kernel signature: the adapter cache key, the cache dataclass and the model
factory (which default to `1.0`), the wrapper, the strategies, the residual classes, the
stateful physics factors, `fit_computation`, plot q-rebinding and the post-fit plot
(which requires `L` and serialises `float(L)` even for `two_component`). The writers and
readers of plot metadata change together: the gap key is omitted outside `laminar_flow`
and the readers tolerate its absence. `heterodyne_stratified_data` passes `None`. The
primary result NPZ merge does not copy the gap today, so only the plot metadata and the
physics-factor dict are affected.

### Value producers to remove

Adding checks above a producer that still fills in a value defeats rules 1, 2, 10 and 13,
so the producers go, and a validated settings object is the authority for every consumer
including direct calls. Draft parsing stays separate from validation at the point of use,
and error identities survive the solver and plot fallback handlers. The plan enumerates
each site; the review of main found at least these families:

- `ConfigManager`: the parse fallback that manufactures `dt`, `start_frame` and `end_frame`,
  and the two environment-gated validation sites that only log.
- Loader: the flat-config conversion, cache-name defaults (1 / 8000 / 0.0054), frame slicing
  (any negative end means "all"), and both `dt = 1.0` reads.
- Cache: q = 0.0054 lookups, a cached target treated as "same as current" when absent, a mean
  labelled as the actual q, `dt = 1.0`, and default or inferred frame fields in both writer
  and reader.
- Validators and schema: `apply_config_defaults`, the schema validator and the frame-range
  helper (including the legacy warning-only 1 / 1000 pair and acceptance of `-1`).
- Models and plots: root `temporal` / `scattering` and the derived `time_length` / `t_start`
  in the stateful heterodyne constructor and the simulated plots; nested
  `analyzer_parameters.temporal` in the homodyne model, the config physics-factor helper and
  both plot paths. Rejection is scoped to the seven settings and their aliases: a root
  `scattering` section may still carry `phi_angles`, which the service reads.
- Optimizer: the gap order in data normalisation (data `L`, legacy geometry,
  `sample_detector_distance`, 2,000,000), `dt` from `experimental_data.dt`, CMA-ES reading
  `q_list[0]` / 0.01 / `dt` twice / `L` again with a factory call that omits `L`, the
  adapter and sequential wrapper `q` and `L` defaults of 1.0, and the out-of-core root `dt`
  with a 0.001 fallback.
- Interactive builder and shared template substitution: literal `q = 0.0237`, `dt = 0.1`,
  and bounds 1 / 1000 (all three substitutions that match a literal go).
- Row-q consumers (preprocessing, quality control, legacy validation, the dt warning) and the
  service's result-q rename are in scope and named in the plan.

### Drafts

The GUI and the generator collect a frame count but no start frame, so an end frame
cannot be derived without defaulting the start to 1, which the rule forbids. Both gain an
explicit `start_frame` and `end_frame` that may be left blank. The template substitution
that matches the literal `0.0237` goes away with the blank templates. The interactive
prompts also ask for `frame_step`, `time_unit` and, in `laminar_flow`, the gap.
`validate_config_file` and the service validator return a three-way status: valid,
incomplete (missing values only), invalid (a supplied value is wrong or the structure is
broken). Question 13 settles the CLI exit status.

## Open questions, with a recommendation each

Time axis

1. **Does `sync_time_axis` keep tolerating the loader's zero-origin versus the model's
   `dt`-origin grid?** The `rtol=1e-10` baselines depend on the grid. Today it trims or
   extends on any length mismatch and never checks coordinates. Recommend tolerating only
   that one-step origin offset and rejecting every other mismatch (see "Time grid").
2. **`compute_g1(dt=None)`, `compute_residual`, `_resolve_time_step`: make `dt` required?**
   Recommend yes. `None` raises instead of falling back to a derived or default value.
   Homodyne kernels already reject `None`; the stateless heterodyne adapter, the wrapper
   and the stratified residual paths still derive or invent it.
3. **Data carries `dt` and the configuration does not.** Recommend error. This reverses
   today's data-first precedence and needs `dt` added to the test configurations that rely on
   it, which you already approved. The number of files is for the plan to measure.
4. **GUI and generator "Frames" is written as `end_frame`**, which is correct only when
   `start_frame` is 1, and neither collects a start frame. Recommend adding explicit,
   blankable `start_frame` and `end_frame` inputs instead of a count.
5. **A cache whose `dt` differs from the configuration.** Recommend rebuild from the HDF5
   file when it is available, else error (extends rule 9, which covers a missing `dt`).
   Today a mismatch is a hard error. A managed cache with no HDF5 source is an error; the
   plain rule applies only to a file classified as a plain NPZ (see "Caches").
6. **A blank draft passed to `validate_config_file`.** Recommend a three-way status:
   valid, incomplete (missing values only), invalid (see "Drafts").

Wavevector and gap

7. **Rule 2 for q.** APS-old keeps a ±10 % band of rows at different q, so a per-row q
   can differ from the chosen one even though the band may include rows at it. Recommend
   comparing only against the chosen closest entry.
8. **Data with no file q list (caller dicts).** Recommend using the configured q. A caller
   `q` must equal it or it is an error. A caller dict that carries a q list but no loader
   metadata has no trusted expected value: recommend the same rule as a plain NPZ (choose
   the closest entry from that list and log the difference).
9. **A file classified as a plain NPZ (no managed-cache context).** Recommend choosing from its own q list by
   the same rule and logging the difference.
10. **APS-old fits one q although it keeps a band of rows.** Recommend confirming that:
    the band stays (the ±10 % default, its configurability and the sparse-band expansion), the fit uses the closest q.
11. **"No substitute number" for the gap.** The kernel signature
    (`compute_g2_scaled`, strategies, `HomodyneModel`, `physics_factors`, plots) needs
    `L`. Recommend `L: float | None`, where `None` is allowed only in modes without shear
    and skips the shear term; `models.py:478` is a precedent. `heterodyne_stratified_data.py:231`
    currently passes `0.0` and should pass `None`.
12. **Writing the gap to outputs in non-`laminar_flow` modes.** Recommend omitting the key
    and making the readers tolerate its absence (see "The gap outside `laminar_flow`").
13. **Exit status of `--validate` for an incomplete but savable draft. Decided: yes.** Scripts see only
    success or failure today. Recommend exit 0 with the word "incomplete" and the list of
    blanks on stdout, and a separate non-zero status for invalid. Note this changes what
    "success" means for scripts that use `--validate` as a gate.
14. **Tolerance for comparing `dt`. Decided: exact equality.** A configuration value and a
    data value are equal only when the float64 values are identical. No tolerance applies, and
    the cache comparison, which used an absolute `1e-12`, follows the same rule: a cache stores
    the configuration's own value, so it round-trips exactly.

## Tests

Search hits on main f87f647 (Python files, fixtures and assertions included, so they bound the work
but do not measure it): 53 for `analyzer_parameters`, 20 for `temporal`, 48 for a quoted `dt`
key, 21 for `HeterodyneModel.from_config`, 8 for `sync_time_axis`. The three clamping tests,
cache, generator, and parity or viz fixtures also change. The `heterodyne_residuals.json`
baseline holds `dt` and is checked, not regenerated. New tests: one per rule above, tests for
each fallback behaviour and each deprecated alias at the consuming boundary (not a ban on
literals, which would also reject the retained `0.1` band and valid explicit-value examples),
tests for time-grid reconciliation and cache classification, and one end-to-end blank-draft
fit that lists every missing setting.

## Delivery

One pull request, one commit per group (time axis, q selection, gap, templates and
generators, cache), each with its tests green. Codex reviews each group. The merge waits
for the owner.

## Risks

- Breaking change: every config and every caller dict that relied on a default now fails.
  The CHANGELOG will list the keys and their new locations (it does not yet).
- The `rtol=1e-10` golden baselines must not move for datasets where neither `dt` nor `q`
  changes under the rule; a baseline that moves otherwise is a bug in this work.
- Shared code that needs `L` (kernels, strategies, plots) is the widest edit. Question 11
  decides its shape and is the one to settle first.
