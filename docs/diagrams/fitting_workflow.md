# xpcsjax Fitting Workflow

The NLSQ fitting pipeline, checked against the dispatch code in
`xpcsjax/optimization/nlsq/` (`__init__.py`, `core.py`, `wrapper.py`).

A fit enters through `fit_nlsq`, is dispatched by analysis mode, config and size,
and returns an `OptimizationResult`. Which anti-degeneracy layers run depends on
the path.

```mermaid
graph TB
    START(["Raw C2 data + mode config"]) --> LOAD["load_xpcs_data"]
    LOAD --> CFG["ConfigManager: resolve analysis_mode + bounds"]
    CFG --> FIT["fit_nlsq"]
    FIT -->|"static_*, laminar_flow"| HOM["fit_nlsq_jax"]
    FIT -->|"two_component"| HET["_fit_nlsq_heterodyne"]

    HOM -->|"cmaes.enable"| CMAES["CMA-ES"]
    HOM -->|"multi_start.enable"| MULTI["LHS multistart"]
    HOM -->|"otherwise"| WRAP["NLSQWrapper: hybrid-streaming / out-of-core / sequential per-angle / stratified-LS / standard"]

    HET -->|"1: enable_cmaes or flat multistart"| FMP["fit_nlsq_multi_phi (joint fit)"]
    HET -->|"2: multi_start.enable"| MULTI
    HET -->|"3: streaming enabled, LARGE or STREAMING"| HYB["hybrid-streaming"]
    HET -->|"4: >= 1M points, stratification on"| STRAT["stratified-LS (double-chunking)"]
    HET -->|"5: otherwise"| INMEM["engine route (StratifiedResidualFunctionJIT)"]
    STRAT -.->|"failed"| INMEM
    INMEM -.->|"declined or failed"| FMP

    CMAES & MULTI & WRAP & FMP & HYB & STRAT & INMEM --> OR["OptimizationResult (params, chi2, uncertainties, diagnostics)"]
    OR --> VIZ["generate_nlsq_plots / GUI"]

    subgraph AD["Anti-degeneracy layers (which run depends on the path)"]
        L1["L1 Per-Angle Reparameterization (all modes)"]
        L2["L2 Hierarchical Optimization (individual per-angle mode only)"]
        L3["L3 Adaptive CV Regularization (all modes)"]
        L4["L4 Gradient-Collapse Monitor (diagnostic)"]
        L5["L5 Shear-Sensitivity Weighting (laminar_flow only)"]
        L1 --> L2 --> L3 --> L4 --> L5
    end

    classDef io fill:#d3f9d8,stroke:#2f9e44,color:#13501f;
    classDef route fill:#ffe3e3,stroke:#c92a2a,color:#5c1212;
    classDef path fill:#ffe8cc,stroke:#d9480f,color:#5c2208;
    classDef layer fill:#f3d9fa,stroke:#862e9c,color:#3d1349;
    classDef solve fill:#c5f6fa,stroke:#0c8599,color:#063d45;
    class START,LOAD,CFG,OR,VIZ io;
    class HOM,HET route;
    class CMAES,MULTI,WRAP,FMP,HYB,STRAT,INMEM path;
    class L1,L2,L3,L4,L5 layer;
    class FIT solve;
```

## Notes

- **The numbered order** is that of `_fit_nlsq_heterodyne`. The first applicable
  path wins; dotted arrows are fallbacks.
- **Chunked GLS** (nlsq's `curve_fit_large` at 1M points or more) is not
  full-batch equivalent for nonlinear models. A memory-selected homodyne
  `STANDARD` fit uses `trf` at every size; chunked GLS is reachable through
  `performance.strategy_override`, as a fallback after a better route fails, or
  as the `LARGE` tier of the heterodyne `NLSQWrapper` (`heterodyne_adapter.py`). A result it
  produced carries `chunked_gls_approximation`.
- **Anti-degeneracy layers L1, L3, L4** are available in all analysis modes. **L2
  (Hierarchical Optimization)** only constructs for `per_angle_mode_actual ==
  "individual"` (`averaged`/`constant` skip the `.fit()` call even when a setup
  banner fires). **L5 (shear-sensitivity weighting)** is `laminar_flow`-only by
  design — the static modes have no flow direction and `two_component`
  (heterodyne) has no shear rate, so L5 short-circuits there.
- **L4 is strictly diagnostic**: monitor-on vs monitor-off is bit-identical
  (the homodyne rtol=1e-10 parity baselines included).
- **`two_component` joint escapes** (CMA-ES / flat multistart) keep-better vs the plain NLSQ joint fit
  and fall back to it on failure; an escape result is tagged
  `nlsq_diagnostics["global_escape"]` and carries NaN covariance by construction, except
  `cmaes_warmstart_auto_skip`, which is the plain fit with its own covariance.
- **Engine route**: the in-memory in-scope-mode path routes through the shared
  `StratifiedResidualFunctionJIT` engine for procedural parity between homodyne
  and heterodyne (no-worse SSR, not bit-identical). If it declines or fails,
  `fit_nlsq_multi_phi` runs instead. A single-angle fit runs both and keeps the
  one with the lower configured-loss cost (chi-squared for `loss: linear`).
