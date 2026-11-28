# Marking the unidentifiable `f0` / `f2` uncertainties (#85)

## Problem
`two_component` determines only `f0*exp(-f1*f2)`. With both `f0` and `f2` free the fit
records `nlsq_diagnostics["covariance_unidentified_parameters"]`, but the parameter
JSON files, the plot-data file, the GUI inspector and the completion log show both
uncertainties as ordinary ones.

## Approaches
- A (chosen, approved by the maintainer): a field on each listed parameter entry. The
  mark travels with the number. Cost: `parameters.json` is the homodyne-compatible
  output, and a reader that rejects unknown fields would fail on affected fits.
- B: one separate list per file. Leaves entries untouched, but the top level of
  `parameters.json` is parameter names only, so an extra key breaks anything that
  loops over it.

## Design
Numbers are kept. Marks go only on listed names, matched by name.

| Output | Mark |
|---|---|
| `parameters.json`, `nlsq_result.json` | `"uncertainty_identifiable": false` on the entry |
| `simulation_config_fitted.json` | `fit.parameters.unidentifiable_uncertainties`: list of names |
| GUI inspector | `<value> (not identifiable)` plus a tooltip |
| completion log | ` (not identifiable)` after the `+/-` value |

- The result NPZ is unchanged: its `metadata_json` already carries the key.
- One reader, `unidentified_parameter_names` (`xpcsjax/utils/diagnostics.py`, JAX-free so
  the GUI can import it), tolerates a missing or non-list value.
- The label is applied before the completion log; applying it twice is a no-op.
- A result without the key is serialised, logged and displayed exactly as before.

## Non-goals
The per-angle result log (`_log_result`), which public `fit_nlsq` does not reach;
direct `fit_nlsq_multi_phi` callers, which receive no label.
