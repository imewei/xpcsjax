# laminar_flow Streaming Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Large `laminar_flow` fits in `averaged` and `constant` modes stream on NLSQ and match stratified least squares, instead of always falling back (#88).

**Architecture:** On the in-scope route xpcsjax divides data and model by `sigma`, chooses the start, calls NLSQ without `sigma`, then checks the cost and computes covariance and status itself. The pure passes live in a new module; `hybrid_streaming.py` only calls them. Every other route keeps today's code.

**Tech Stack:** Python 3.12+, JAX 0.12.1, NLSQ 0.8.1 `AdaptiveHybridStreamingOptimizer`, NumPy, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-laminar-streaming-design.md`

## Global Constraints

- jax 0.12.1 and nlsq 0.8.1 stay. NLSQ is not modified.
- In scope: plain (non-hierarchical) branch, `laminar_flow`, per-angle scaling on, mode `averaged` or `constant`, and no `group_variance_indices` while layer 3 is on. Everything else behaves as today.
- A row is fitted if it is off the diagonal and `sigma > 1e-10`.
- Cost guard: reject a non-finite parameter or cost, or `end > start * (1 + 1e-9)`.
- Matching tolerances: `averaged` chi-squared `1e-8` relative, parameters within 0.01 stratified standard errors, uncertainties 1%, fixed parameters exact. `constant`: identical frozen contrast and offset; weighted cost at one shared vector `1e-8` relative; streaming chi-squared no higher than stratified's by more than `1e-8` relative.
- Never loosen a tolerance. If a matching test misses, stop and report the numbers.
- Only two existing-test changes are approved: replacing `test_laminar_sigma_fit_reports_its_stratified_fallback`, and adding a `callback` argument to `_CapturingOptimizer.fit` in `_hybrid_streaming_fixtures.py` with no assertion changed. Any other: stop and ask.
- Run everything with `uv run --no-sync`; set `QT_QPA_PLATFORM=offscreen` for pytest.
- Stage explicit paths, never `git add -A`. After each task that changes code: `graphify update .` and commit the graph files as `chore(graphify): refresh code graph`.
- Commits: conventional, subject at most 50 characters, body says why, no AI attribution.
- Do not push, open a PR or merge without asking.

## Review Focus

1. A shared `(1, n_t, n_t)` `sigma` slab weights every angle, not an index error (Task 1).
2. The real 1.2-million-row laminar Jacobian reports uncertainties, not unknown, although the rank cutoff grows with the row count (Task 3, matching tests).
3. Angles in non-ascending loader order with uneven `sigma`: each angle gets its own (Task 3).
4. Unequal per-angle scaling bounds in `constant` mode: reported frozen values are not clipped per angle (Task 3).
5. A final chunk smaller than `chunk_size`, down to one row, gives the unchunked result (Task 1).

## Files

| File | Change |
|---|---|
| `xpcsjax/optimization/nlsq/strategies/hybrid_streaming_whitened.py` | New: whitening, start, guard, covariance, gradient, status |
| `xpcsjax/optimization/exceptions.py` | New `NLSQNoObservationsError` |
| `xpcsjax/optimization/nlsq/strategies/hybrid_streaming.py` | Route predicate and wiring |
| `xpcsjax/optimization/nlsq/strategies/hybrid_streaming_layers.py` | `whitened_route` flag: bounds, banner, layers 4 and 5 |
| `xpcsjax/optimization/nlsq/wrapper_stratified_route.py` | Honor the strategy's status |
| `tests/optimization/test_hybrid_streaming_whitened.py` | New unit tests |
| `tests/optimization/test_laminar_streaming_route.py` | New route tests |
| `tests/optimization/test_streaming_sigma.py` | Replace the refusal test |
| `tests/optimization/_hybrid_streaming_fixtures.py` | `callback` argument |
| `docs/source/theory/anti_degeneracy.rst`, `CHANGELOG.md` | Documentation |

---

### Task 1: Observations, whitening and starting scaling

**Files:**
- Create: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming_whitened.py`
- Modify: `xpcsjax/optimization/exceptions.py`
- Test: `tests/optimization/test_hybrid_streaming_whitened.py`

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces (`x` is `(n, 3)` int32 `(phi_idx, t1_idx, t2_idx)`; `model_fn(x_batch, *params)` returns `(n,)`, or a scalar for one row):
  - `class NLSQNoObservationsError(NLSQOptimizationError)`
  - `whiten_observations(x_data, y_data, sigma_grid: np.ndarray | None, *, n_phi: int, chunk_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]` returning kept `x`, kept `y / sigma` and the `(n_phi, n_t, n_t)` `1/sigma` grid
  - `whiten_model(model_fn, inv_sigma: np.ndarray | None) -> Callable`
  - `weighted_cost(model_fn, x, y, params, *, chunk_size: int) -> float` (sum of squared residuals)
  - `averaged_scaling_start(model_fn, x, y, params, bounds, *, chunk_size: int) -> tuple[np.ndarray, bool]`; `params` is `[contrast, offset, *physical]`, the flag says whether the least-squares pair was kept

- [ ] **Step 1: Write the failing tests**

```python
"""Unit tests for the whitened laminar streaming passes."""

import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.optimization.exceptions import NLSQNoObservationsError
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as hw


def _model(x_batch, contrast, offset, rate):
    x = jnp.atleast_2d(x_batch)
    return jnp.squeeze(offset + contrast * jnp.exp(-rate * x[:, 1]))


def _rows(n, n_t=10, n_phi=1):
    i = np.arange(n)
    return np.column_stack([i % n_phi, i % n_t, (i + 1) % n_t]).astype(np.int32)


def _data(n=20, truth=(0.3, 0.8, 0.2)):
    x = _rows(n)
    return x, np.asarray(_model(x, *truth))


def test_rows_at_or_below_the_floor_are_dropped():
    x, y = _rows(6), np.arange(1.0, 7.0)
    sigma = np.ones((1, 10, 10))
    for row, value in ((1, 1e-10), (2, 0.0), (3, 0.5)):
        sigma[0, x[row, 1], x[row, 2]] = value
    x_kept, y_kept, _ = hw.whiten_observations(x, y, sigma, n_phi=1, chunk_size=4)
    np.testing.assert_array_equal(x_kept, x[[0, 3, 4, 5]])
    np.testing.assert_allclose(y_kept, [1.0, 8.0, 5.0, 6.0])
    np.testing.assert_array_equal(y, np.arange(1.0, 7.0))


def test_shared_sigma_slab_serves_every_angle():
    x, y = _rows(9, n_phi=3), np.ones(9)
    _, y_kept, inv = hw.whiten_observations(
        x, y, np.full((1, 10, 10), 0.5), n_phi=3, chunk_size=4
    )
    assert inv.shape == (3, 10, 10)
    np.testing.assert_allclose(y_kept, 2.0)


def test_no_sigma_is_unit_weight():
    x, y = _data()
    x_kept, y_kept, inv = hw.whiten_observations(x, y, None, n_phi=1, chunk_size=7)
    assert inv is None
    np.testing.assert_array_equal(x_kept, x)
    np.testing.assert_array_equal(y_kept, y)
    assert hw.whiten_model(_model, None) is _model


@pytest.mark.parametrize("n_rows", [6, 0])
def test_nothing_observed_raises_past_the_fallback_handler(n_rows):
    with pytest.raises(NLSQNoObservationsError):
        hw.whiten_observations(
            _rows(n_rows), np.ones(n_rows), np.full((1, 10, 10), 1e-12), n_phi=1, chunk_size=4
        )
    caught = (ValueError, RuntimeError, MemoryError, OSError)
    assert not issubclass(NLSQNoObservationsError, caught)


def test_whiten_model_scales_by_the_grid():
    x = _rows(5)
    inv = np.arange(100.0).reshape(1, 10, 10)
    weighted = hw.whiten_model(_model, inv)
    expected = np.asarray(_model(x, 0.3, 0.8, 0.2)) * inv[x[:, 0], x[:, 1], x[:, 2]]
    np.testing.assert_allclose(weighted(x, 0.3, 0.8, 0.2), expected, rtol=1e-12)
    assert np.ndim(weighted(x[0], 0.3, 0.8, 0.2)) == 0


@pytest.mark.parametrize("chunk_size", [1, 2, 100])
def test_weighted_cost_does_not_depend_on_chunking(chunk_size):
    x, y = _data(5)
    p = np.array([0.1, 1.0, 0.2])
    expected = float(np.sum((y - np.asarray(_model(x, *p))) ** 2))
    got = hw.weighted_cost(_model, x, y, p, chunk_size=chunk_size)
    assert got == pytest.approx(expected, rel=1e-12)


def _start(p0, bounds=None):
    x, y = _data()
    return hw.averaged_scaling_start(_model, x, y, np.array(p0), bounds, chunk_size=7)


def test_start_solves_noise_free_scaling():
    start, used = _start([0.1, 1.0, 0.2])
    assert used
    np.testing.assert_allclose(start, [0.3, 0.8, 0.2], atol=1e-10)


def test_start_is_clipped_to_bounds():
    bounds = (np.array([0.0, 0.5, 0.0]), np.array([0.2, 1.5, 1.0]))
    start, used = _start([0.1, 1.2, 0.2], bounds)
    assert used
    np.testing.assert_allclose(start[:2], [0.2, 0.8], atol=1e-10)


def test_costlier_clipped_start_is_not_used():
    bounds = (np.array([0.0, 0.5, 0.0]), np.array([0.0, 1.5, 1.0]))
    start, used = _start([0.29, 0.8, 0.2], bounds)
    assert not used
    np.testing.assert_array_equal(start, [0.29, 0.8, 0.2])


def test_dependent_columns_keep_the_start():
    start, used = _start([0.1, 1.0, 0.0])  # rate 0: both columns are constant
    assert not used
    np.testing.assert_array_equal(start, [0.1, 1.0, 0.0])
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run --no-sync pytest tests/optimization/test_hybrid_streaming_whitened.py -q`
Expected: collection error, `cannot import name 'NLSQNoObservationsError'`.

- [ ] **Step 3: Implement the five names**

- Mask and divide in `chunk_size` slices; never build a flat per-row `sigma` array, and never modify the input arrays.
- `sigma_grid` arrives in sorted-angle order. Axis 0 must be `n_phi` or 1 (broadcast it); otherwise raise `ValueError`. The inverse grid is one array, zero where `sigma <= 1e-10`.
- `averaged_scaling_start`: the two columns are `model_fn(x, 1, 0, *params[2:])` and `model_fn(x, 0, 1, *params[2:])`. Accumulate the `R` factor of `[column1, column0, y]` by chunked QR; it gives the solution and the cost of any pair, `‖R[:2,:2] v − R[:2,2]‖² + R[2,2]²`. Dependent means the smallest singular value of the column-normalized `R[:2,:2]` is at most `eps * max(n, 2)` times the largest. Keep the clipped solution only if its cost is strictly lower.
- A standalone probe showed compile time flat (0.12 to 0.14 s) for a jitted model closing over a 1 to 80 MB grid, so closing over the grid is acceptable. It was not measured through NLSQ.

- [ ] **Step 4: Run the tests**

Same command. Expected: all pass.

- [ ] **Step 5: Commit**

`feat(nlsq): add whitened streaming passes`, then the graph commit.

### Task 2: Result guard, covariance, gradient and status

**Files:**
- Modify: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming_whitened.py`
- Test: `tests/optimization/test_hybrid_streaming_whitened.py`

**Interfaces:**
- Consumes: `weighted_cost` conventions from Task 1.
- Produces:
  - `check_streaming_result(popt: np.ndarray, start_cost: float, end_cost: float) -> None`, raising `RuntimeError("streaming result rejected: ...")`
  - `data_covariance(model_fn, x, y, params, *, n_params_effective: int, chunk_size: int) -> np.ndarray` (`(p, p)`, all NaN when unknown)
  - `half_cost_gradient(model_fn, x, y, *, chunk_size: int) -> Callable[[np.ndarray], np.ndarray]`
  - `streaming_convergence_status(result: Mapping[str, Any]) -> str`

- [ ] **Step 1: Write the failing tests** (append; add `import jax` to the imports)

```python
@pytest.mark.parametrize(
    "popt, end",
    [([np.nan], 1.0), ([1.0], np.inf), ([1.0], 100.0 * (1 + 2e-9))],
)
def test_bad_results_are_rejected(popt, end):
    with pytest.raises(RuntimeError, match="streaming result rejected"):
        hw.check_streaming_result(np.array(popt), 100.0, end)


@pytest.mark.parametrize("end", [50.0, 100.0, 100.0 * (1 + 0.5e-9)])
def test_cost_within_tolerance_is_accepted(end):
    hw.check_streaming_result(np.array([1.0]), 100.0, end)


@pytest.mark.parametrize(
    "result, status",
    [
        ({"success": True, "convergence_reason": "Gradient norm below tolerance"}, "converged"),
        ({"success": False, "convergence_reason": "Maximum iterations reached"}, "max_iter"),
        ({"success": False, "convergence_reason": "Phase failed", "status": 0}, "failed"),
        ({"success": False}, "failed"),
    ],
)
def test_status_comes_from_the_top_level_reason(result, status):
    assert hw.streaming_convergence_status(result) == status


def _noisy(n=40):
    x, y = _data(n)
    return x, y + np.random.default_rng(0).normal(0.0, 1e-3, n)


def _full_residual(x, y):
    return lambda p: jnp.asarray(y) - _model(x, *p)


def test_covariance_matches_the_normal_equations():
    x, y = _noisy()
    p = jnp.array([0.3, 0.8, 0.2])
    J = np.asarray(jax.jacfwd(_full_residual(x, y))(p))
    r = np.asarray(_full_residual(x, y)(p))
    expected = np.linalg.inv(J.T @ J) * (r @ r) / (len(y) - 5)
    got = hw.data_covariance(_model, x, y, np.asarray(p), n_params_effective=5, chunk_size=7)
    np.testing.assert_allclose(got, expected, rtol=1e-8)


def _summed(x_batch, a, b, offset):
    x = jnp.atleast_2d(x_batch)
    return jnp.squeeze(offset + (a + b) * x[:, 1])


@pytest.mark.parametrize("case", ["dependent", "non_finite", "too_few_rows"])
def test_covariance_is_unknown_when_it_cannot_be_certified(case):
    x, y = _noisy(5 if case == "too_few_rows" else 40)
    model = _summed if case == "dependent" else _model
    if case == "non_finite":
        y = y.copy()
        y[0] = np.nan
    got = hw.data_covariance(
        model, x, y, np.array([0.3, 0.8, 0.2]), n_params_effective=5, chunk_size=7
    )
    assert got.shape == (3, 3) and np.all(np.isnan(got))


def test_chunked_gradient_matches_half_the_cost():
    x, y = _noisy()
    p = np.array([0.1, 1.0, 0.3])
    full = jax.grad(lambda q: 0.5 * jnp.sum(_full_residual(x, y)(q) ** 2))(jnp.asarray(p))
    got = hw.half_cost_gradient(_model, x, y, chunk_size=7)(p)
    np.testing.assert_allclose(got, np.asarray(full), rtol=1e-12)
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run --no-sync pytest tests/optimization/test_hybrid_streaming_whitened.py -q`
Expected: new tests fail with `has no attribute`.

- [ ] **Step 3: Implement the four functions**

- `data_covariance`: chunked `jax.jacfwd` of the residual, chunked QR to `R`, summed squared residuals as `cost`. Return NaN if any Jacobian entry or the cost is non-finite, or `n <= n_params_effective`; then NaN if `rank_deficient_covariance(R, cost=cost / 2, n_data=n, pair=None)` (from `xpcsjax.optimization.nlsq.covariance`) is not `None`; otherwise `inv(R) @ inv(R).T * cost / (n - n_params_effective)`.
- `streaming_convergence_status`: `success` → `converged`; `convergence_reason == "Maximum iterations reached"` → `max_iter`; else `failed`.

- [ ] **Step 4: Run the tests.** Expected: all pass.

- [ ] **Step 5: Commit** `feat(nlsq): certify streaming results`, then the graph commit.

### Task 3: Wire the whitened route

**Files:**
- Modify: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming.py` (mode resolution near 650-691, data preparation near 1042-1090, model wrapper near 1185-1215, after the solve near 1472-1496, bounds clip near 1574-1577, `info` near 1649-1710)
- Modify: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming_layers.py:101-128, 147-168, 209-226, 288-309, 486-494`
- Modify: `xpcsjax/optimization/nlsq/wrapper_stratified_route.py:453`
- Test: `tests/optimization/test_laminar_streaming_route.py` (new), `tests/optimization/test_streaming_sigma.py:68-80`

**Interfaces:**
- Consumes: everything from Tasks 1 and 2; `data_prep.sigma_in_sorted_phi_order`; `adaptive_regularization.l3_is_enabled` (import it where `hybrid_streaming_layers.py` does).
- Produces:
  - `configure_streaming_layers(..., whitened_route: bool = False)`
  - `info["convergence_status"]` on the whitened route
  - `info["hybrid_streaming_diagnostics"]` keys `solver_status`, `convergence_reason`, `weighted_cost`, `start_weighted_cost`

- [ ] **Step 1: Replace the refusal test** in `tests/optimization/test_streaming_sigma.py` with:

```python
def test_laminar_sigma_fit_streams_whitened_data(monkeypatch):
    """The solver gets data divided by sigma, and no sigma."""
    calls = _spy_on_real_fit(monkeypatch)

    result = _laminar_streaming_fit(monkeypatch, np.full((_N_PHI, _N_T, _N_T), 0.01))

    assert len(calls) == 1 and calls[0]["sigma"] is None
    x = calls[0]["x"].astype(int)
    assert np.all(x[:, 1] != x[:, 2])
    g2 = laminar._synthetic_data("laminar_flow", n_t=_N_T, n_phi=_N_PHI)["g2"]
    np.testing.assert_allclose(
        calls[0]["y"], g2[x[:, 0], x[:, 1], x[:, 2]] / 0.01, rtol=1e-12
    )
    assert result.recovery_actions == ["hybrid_streaming_optimizer_method"]
    assert not result.device_info.get("fallback_occurred")


def test_laminar_streaming_failure_reports_its_stratified_fallback(monkeypatch):
    from nlsq.streaming.adaptive_hybrid import AdaptiveHybridStreamingOptimizer

    def fail(self, *args, **kwargs):
        raise RuntimeError("forced streaming failure")

    monkeypatch.setattr(AdaptiveHybridStreamingOptimizer, "fit", fail)

    result = _laminar_streaming_fit(monkeypatch, np.full((_N_PHI, _N_T, _N_T), 0.01))

    assert result.recovery_actions == ["stratified_least_squares_method"]
    assert result.device_info["fallback_occurred"] is True
    assert (
        "hybrid streaming: RuntimeError: forced streaming failure"
        in result.device_info["fallback_reason"]
    )
    assert result.convergence_status == "converged"
    assert np.isfinite(np.asarray(result.uncertainties)).all()
```

- [ ] **Step 2: Write the route tests** in `tests/optimization/test_laminar_streaming_route.py`:

```python
"""laminar_flow streaming against stratified least squares, and its guards."""

from pathlib import Path

import numpy as np
import pytest
import yaml

import xpcsjax
from tests.optimization import _hybrid_streaming_fixtures as small
from tests.optimization import test_fixed_parameters_integration as laminar
from xpcsjax.optimization.exceptions import NLSQNoObservationsError
from xpcsjax.optimization.nlsq import parameter_utils
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened

_BLOCK = yaml.safe_load(
    (Path(xpcsjax.__file__).parent / "config/templates/xpcsjax_laminar_flow.yaml").read_text(
        encoding="utf-8"
    )
)["optimization"]["nlsq"]["hybrid_streaming"]
_STREAMED = ["hybrid_streaming_optimizer_method"]
_STRATIFIED = ["stratified_least_squares_method"]
_POOR = {"D0": 9600.0, "alpha": -1.08, "gamma_dot_t0": 0.013, "beta": 0.15}
_SHEAR_OFFSET = {"gamma_dot_t_offset": 0.002, "phi0": 5.0}


def _uniform(n_phi):
    return np.full((n_phi, 10, 10), 0.01)


def _uneven(n_phi):
    return np.random.default_rng(7).uniform(0.005, 0.02, size=(n_phi, 10, 10))


def _fit(
    monkeypatch,
    sigma,
    *,
    route="streaming",
    start=None,
    truth=None,
    d_offset=37.5,
    anti_degeneracy=None,
    phi_order=None,
):
    """One public fit of the tiled 1.2M-point dataset on the chosen route."""
    n_phi = sigma.shape[0]
    with monkeypatch.context() as mp:
        mp.setattr(laminar, "DT", 0.1)
        true_values = {**laminar.TRUE_PHYSICAL_LAMINAR, **(truth or {})}
        mp.setattr(laminar, "TRUE_PHYSICAL_LAMINAR", true_values)
        mp.setitem(laminar._PHYSICAL_BY_MODE, "laminar_flow", true_values)
        extra = {"hybrid_streaming": {**_BLOCK, "enable": True, "enable_checkpoints": False}}
        if route == "stratified":
            extra = {"use_streaming": False, "hybrid_streaming": {"enable": False}}
        if anti_degeneracy is not None:
            extra["anti_degeneracy"] = anti_degeneracy
        data, config = laminar._hybrid_streaming_fake_stratify_and_config(
            monkeypatch=mp,
            n_phi=n_phi,
            extra_nlsq=extra,
            fixed_parameters={"D_offset": d_offset},
        )
        if route == "stratified":
            standard = StrategyDecision(
                strategy=NLSQStrategy.STANDARD,
                threshold_gb=1000.0,
                index_memory_gb=0.001,
                peak_memory_gb=0.001,
                reason="forced",
            )
            mp.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: standard)
        stratify = wrapper_module.NLSQWrapper._apply_stratification_if_needed

        def with_sigma(self, *args, **kwargs):
            out = stratify(self, *args, **kwargs)
            out.sigma = sigma
            if phi_order is not None:  # loader order differs from ascending phi
                out.phi_raw = np.asarray(data["phi"])[phi_order]
                out.sigma = sigma[phi_order]
            return out

        mp.setattr(wrapper_module.NLSQWrapper, "_apply_stratification_if_needed", with_sigma)
        values = config.config["initial_parameters"]["values"]
        names = config.config["initial_parameters"]["parameter_names"]
        for name, value in (start or {}).items():
            values[names.index(name)] = value
        return fit_nlsq_jax(data, config, use_adapter=False)


def _assert_matches(stream, strat, *, uncertainties=True):
    assert stream.recovery_actions == _STREAMED
    assert not stream.device_info.get("fallback_occurred")
    assert stream.convergence_status == strat.convergence_status == "converged"
    assert stream.chi_squared == pytest.approx(strat.chi_squared, rel=1e-8)
    unc = np.asarray(strat.uncertainties)
    free = unc > 0
    diff = np.abs(np.asarray(stream.parameters) - np.asarray(strat.parameters))
    assert np.all(diff[free] <= 0.01 * unc[free])
    assert np.all(diff[~free] == 0)
    assert np.all(np.asarray(stream.uncertainties)[~free] == 0)
    if uncertainties:
        np.testing.assert_allclose(
            np.asarray(stream.uncertainties)[free], unc[free], rtol=0.01
        )


def test_poor_start_matches_stratified(monkeypatch):
    kwargs = {"start": _POOR}
    stream = _fit(monkeypatch, _uniform(3), **kwargs)
    _assert_matches(stream, _fit(monkeypatch, _uniform(3), route="stratified", **kwargs))


def test_uneven_sigma_with_unsorted_angles_matches_stratified(monkeypatch):
    from nlsq.streaming.adaptive_hybrid import AdaptiveHybridStreamingOptimizer

    weighting = []
    original = AdaptiveHybridStreamingOptimizer.fit

    def spy(self, *args, **kwargs):
        weighting.append(self.config.enable_residual_weighting)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AdaptiveHybridStreamingOptimizer, "fit", spy)
    kwargs = {"truth": _SHEAR_OFFSET, "d_offset": 50.0, "phi_order": [4, 1, 0, 3, 2]}
    stream = _fit(monkeypatch, _uneven(5), **kwargs)
    _assert_matches(stream, _fit(monkeypatch, _uneven(5), route="stratified", **kwargs))
    assert weighting == [False]
    assert stream.nlsq_diagnostics["shear_weighting"] == "laminar_flow_inactive"


def test_rows_below_the_sigma_floor_stay_out_of_fit_and_covariance(monkeypatch):
    sigma = _uniform(3)
    rng = np.random.default_rng(7)
    sigma[rng.random(sigma.shape) < 0.05] = 0.0
    sigma[0, 0, 1] = 1e-12
    off_diagonal = ~np.eye(10, dtype=bool)
    observed = int(np.count_nonzero((sigma > 1e-10) & off_diagonal[None]))
    from nlsq.streaming.adaptive_hybrid import AdaptiveHybridStreamingOptimizer

    sizes, covariance_rows = [], []
    original = AdaptiveHybridStreamingOptimizer.fit
    original_covariance = whitened.data_covariance

    def spy(self, *args, **kwargs):
        sizes.append(len(kwargs["data_source"][1]))
        return original(self, *args, **kwargs)

    def covariance_spy(model_fn, x, y, params, **kwargs):
        covariance_rows.append(len(y))
        return original_covariance(model_fn, x, y, params, **kwargs)

    monkeypatch.setattr(AdaptiveHybridStreamingOptimizer, "fit", spy)
    monkeypatch.setattr(whitened, "data_covariance", covariance_spy)
    stream = _fit(monkeypatch, sigma)
    strat = _fit(monkeypatch, sigma, route="stratified")
    assert sizes == covariance_rows == [observed * 4000]
    # No uncertainty comparison: on these tiled rows stratified subtracts each
    # excluded cell once, not once per row (#93), so its count is about 5% high.
    _assert_matches(stream, strat, uncertainties=False)


def test_no_observed_row_raises_without_fallback(monkeypatch):
    fallbacks = []
    monkeypatch.setattr(
        wrapper_module.NLSQWrapper,
        "_fit_with_stratified_least_squares",
        lambda self, *a, **k: fallbacks.append(1),
    )
    with pytest.raises(NLSQNoObservationsError):
        _fit(monkeypatch, np.full((3, 10, 10), 1e-12))
    assert fallbacks == []


def _fake_optimizer(monkeypatch, reply):
    """Replace NLSQ with a solver that answers ``reply(p0)``; return what it was given."""
    seen = {}

    class Fake:
        def __init__(self, config):
            seen["config"] = config

        def fit(self, **kwargs):
            seen.update(kwargs)
            return reply(np.asarray(kwargs["p0"], dtype=float))

    monkeypatch.setattr(hs, "AdaptiveHybridStreamingOptimizer", Fake)
    return seen


def _echo(**extra):
    return lambda p0: {"x": p0, "success": True, "streaming_diagnostics": {}, **extra}


@pytest.mark.parametrize("scale", [np.nan, 2.0])
def test_unusable_result_falls_back_with_the_reason(monkeypatch, scale):
    def reply(p0):
        x = p0.copy()
        x[2] *= scale  # D0 in the [contrast, offset, D0, ...] solver layout
        return {"x": x, "success": True, "streaming_diagnostics": {}}

    _fake_optimizer(monkeypatch, reply)
    result = _fit(monkeypatch, _uniform(3))
    assert result.recovery_actions == _STRATIFIED
    assert "streaming result rejected" in result.device_info["fallback_reason"]


@pytest.mark.parametrize(
    "success, reason, status",
    [
        (True, "Cost change below tolerance", "converged"),
        (False, "Maximum iterations reached", "max_iter"),
        (False, "Phase failed", "failed"),
    ],
)
def test_status_reaches_the_result(monkeypatch, success, reason, status):
    _fake_optimizer(
        monkeypatch, _echo(success=success, convergence_reason=reason, status=0)
    )
    result = _fit(monkeypatch, _uniform(3))
    assert result.recovery_actions == _STREAMED
    assert result.convergence_status == status
    assert result.streaming_diagnostics["convergence_reason"] == reason
    assert result.streaming_diagnostics["solver_status"] == 0


def test_dependent_parameters_report_unknown_uncertainties(monkeypatch):
    stratify_config = laminar._config

    def with_fixed_beta(mode, fixed_parameters=None, **kwargs):
        return stratify_config(mode, {**(fixed_parameters or {}), "beta": 0.0}, **kwargs)

    monkeypatch.setattr(laminar, "_config", with_fixed_beta)
    _fake_optimizer(monkeypatch, _echo())
    result = _fit(monkeypatch, _uniform(3), start={"beta": 0.0})
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    assert np.isnan(np.asarray(result.uncertainties)).any()


def test_constant_mode_streams_the_stratified_frozen_scaling(monkeypatch):
    frozen = {}

    def record(key, target, name):
        original = getattr(target, name)

        def spy(*args, **kwargs):
            frozen[key] = original(*args, **kwargs)
            return frozen[key]

        monkeypatch.setattr(target, name, spy)

    record("streaming", hs, "_compute_quantile_per_angle_scaling")
    record("stratified", parameter_utils, "compute_quantile_per_angle_scaling")
    kwargs = {"anti_degeneracy": {"per_angle_mode": "constant"}}
    stream = _fit(monkeypatch, _uniform(3), **kwargs)
    strat = _fit(monkeypatch, _uniform(3), route="stratified", **kwargs)
    assert stream.recovery_actions == _STREAMED
    assert stream.convergence_status == "converged"
    for ours, theirs in zip(frozen["streaming"], frozen["stratified"], strict=True):
        np.testing.assert_array_equal(ours, theirs)
    # stratified's evaluator and the streaming one, at the same final vector
    assert stream.streaming_diagnostics["weighted_cost"] == pytest.approx(
        stream.chi_squared, rel=1e-8
    )
    assert stream.chi_squared <= strat.chi_squared * (1 + 1e-8)


def _direct(monkeypatch, *, mode="auto", bounds=None, names=None, extra_ad=None, hybrid=None):
    """Call the strategy on a small dataset with a fake solver."""
    data, n_phi = small._laminar_dataset(n_phi=3, n_t=5)
    data.sigma = np.full((n_phi, 5, 5), 0.02)
    names = names or small._PHYSICAL_NAMES
    values = {"D0": 1000.0, "alpha": 0.5, "D_offset": 10.0, "gamma_dot_t0": 0.01,
              "beta": 0.1, "gamma_dot_t_offset": 0.001, "phi0": 0.0}
    p0 = np.concatenate([np.full(n_phi, 0.3), np.full(n_phi, 1.0), [values[n] for n in names]])
    if bounds is None:  # ``names`` is always a prefix of the physical names
        full = small._constant_mode_initial_and_bounds(n_phi)[1]
        bounds = tuple(b[: 2 * n_phi + len(names)] for b in full)
    seen = _fake_optimizer(monkeypatch, _echo())
    monkeypatch.setattr(hs, "HYBRID_STREAMING_AVAILABLE", True)
    monkeypatch.setattr(hs, "HybridStreamingConfig", lambda **kw: kw)
    popt, _, info = hs.fit_with_stratified_hybrid_streaming(
        stratified_data=data,
        per_angle_scaling=True,
        physical_param_names=names,
        initial_params=p0,
        bounds=bounds,
        logger=small._NullLogger(),
        hybrid_config=hybrid or {},
        anti_degeneracy_config={"per_angle_mode": mode, **(extra_ad or {})},
    )
    return seen, popt, info, data


def test_constant_mode_uses_the_widest_bounds_and_keeps_the_frozen_values(monkeypatch):
    lower = np.array([0.0, 0.2, 0.0, 0.6, 0.5, 0.7, 1.0, 0.1, 0.0, 0.0, -1.0, -1.0, -180.0])
    upper = np.array([0.4, 1.0, 0.8, 1.4, 1.5, 1.3, 1e5, 2.0, 100.0, 100.0, 1.0, 1.0, 180.0])
    captured = {}
    original = hs._compute_quantile_per_angle_scaling

    def spy(**kwargs):
        captured.update(kwargs)
        captured["out"] = original(**kwargs)
        return captured["out"]

    monkeypatch.setattr(hs, "_compute_quantile_per_angle_scaling", spy)
    _, popt, _, _ = _direct(monkeypatch, mode="constant", bounds=(lower, upper))
    assert captured["contrast_bounds"] == (0.0, 1.0)
    assert captured["offset_bounds"] == (0.5, 1.5)
    np.testing.assert_array_equal(popt[:3], captured["out"][0])
    np.testing.assert_array_equal(popt[3:6], captured["out"][1])
    assert popt[0] > upper[0]  # a per-angle clip would have moved it


def test_averaged_start_is_labelled(monkeypatch):
    seen, _, info, _ = _direct(monkeypatch)
    assert seen["sigma"] is None
    assert info["anti_degeneracy"]["averaged"]["method"] == "weighted_least_squares_start"


@pytest.mark.parametrize(
    "case",
    [
        {
            "mode": "individual",
            "extra_ad": {"hierarchical": {"enable": False}},
        },
        {
            "names": ["D0", "alpha", "D_offset"],
            "extra_ad": {"hierarchical": {"enable": False}},
        },
        {
            "hybrid": {
                "enable_group_variance_regularization": True,
                "group_variance_indices": [[0, 1]],
            }
        },
    ],
    ids=["individual", "static", "custom_groups"],
)
def test_other_routes_keep_the_flat_sigma(monkeypatch, case):
    seen, _, info, data = _direct(monkeypatch, **case)
    y = np.asarray(seen["data_source"][1])
    assert seen["sigma"] is not None and seen["sigma"].shape == y.shape
    np.testing.assert_array_equal(y, data.g2_flat)
    assert "convergence_status" not in info
```

- [ ] **Step 3: Run the new tests and see them fail**

Run: `uv run --no-sync pytest tests/optimization/test_laminar_streaming_route.py tests/optimization/test_streaming_sigma.py -q`
Expected: matching tests report `stratified_least_squares_method`; `test_other_routes_keep_the_flat_sigma` and the forced-fallback test pass already.

- [ ] **Step 4: Add the flag to `configure_streaming_layers`**

When `whitened_route`:
- mode `constant`: quantile bounds are `(min lower, max upper)` over `bounds[:n_phi]` and `bounds[n_phi:2*n_phi]`, as `stratified_ls.py:330-338` does;
- mode `averaged`: the layer 1 banner says the start is the weighted least-squares pair, or the quantile mean if that pair is dependent or costlier;
- no shear weighter is built, and neither is the "auto-enabling hierarchical" warning logged.

- [ ] **Step 5: Wire `hybrid_streaming.py`**

```python
l3_on = enable_group_variance_regularization or (
    per_angle_scaling and l3_is_enabled(regularization_config)
)
whitened_route = (
    is_laminar_flow
    and per_angle_scaling
    and per_angle_mode_actual in ("averaged", "constant")
    and not (group_variance_indices_raw is not None and l3_on)
)
```

Import the new module as `from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened` and call every pass as `whitened.<name>(...)`, so the tests can spy on them. In order, each only when `whitened_route`:
1. Data: skip the all-diagonal `ValueError` (`whiten_observations` raises instead). Replace the flat `sigma` gather: `grid = getattr(stratified_data, "sigma", None)`, order it with `sigma_in_sorted_phi_order(grid, getattr(stratified_data, "phi_raw", None))`, call `whiten_observations`, leave `sigma = None` and still pass `sigma=sigma` to `optimizer.fit`.
2. Model: after the fixed-parameter wrapper, `active_model_fn = whiten_model(active_model_fn, inv_sigma)`.
3. Start: if `use_averaged_scaling`, take `fit_initial_params` from `averaged_scaling_start`. Compute `start_cost`.
4. After the solve and before `finalize_covariance`: `end_cost = weighted_cost(...)`, `check_streaming_result(...)`, then `result["pcov"] = data_covariance(...)` with `n_params_effective = 2 * n_phi + _n_phys_free` if `use_averaged_scaling`, else the length of the solver vector `result["x"]`.
5. Bounds clip: with `use_fixed_scaling`, clip only `popt[2 * n_phi:]`.
6. `info`: set `convergence_status` and `convergence_reason` from `result`, add the four diagnostics keys, never set `info["status"]`. The averaged `method` is `weighted_least_squares_start` when that pair was used, else `quantile_estimation_averaged`.

- [ ] **Step 6: Honor the status** at `wrapper_stratified_route.py:453`:

```python
convergence_status=info.get("convergence_status")
or ("converged" if info.get("success", False) else "failed"),
```

- [ ] **Step 7: Run the new and the existing tests**

Run: `uv run --no-sync pytest tests/optimization tests/review_r1 tests/parity tests/test_debug_audit_regressions.py -n 6 -q --deselect "tests/optimization/test_heterodyne_joint_escapes.py::test_individual_cmaes_escape_returns_scaling_first" --deselect "tests/optimization/test_fixed_parameters_integration.py::test_fixed_parameter_survives_stratified_ls_fit"`
Expected: all pass (the two deselected nodes run in Task 6). `test_fixed_parameter_survives_hybrid_streaming_fit` and the whitened-data test run the real solver with two iterations; if the cost guard rejects either, stop and report.

- [ ] **Step 8: Commit** `fix(nlsq): stream weighted laminar_flow fits` (body: NLSQ refuses `sigma`, so these fits never streamed; refs #88), then the graph commit.

### Task 4: Feed the layer 4 monitor

**Files:**
- Modify: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming_layers.py:415-417`
- Modify: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming.py` (config near 799-838, solve near 1437, `info` near 1707)
- Modify: `tests/optimization/_hybrid_streaming_fixtures.py:59-68`
- Test: `tests/optimization/test_laminar_streaming_route.py`

**Interfaces:**
- Consumes: `half_cost_gradient`; `gradient_monitor.build_gradient_collapse_callback(monitor, grad_fn)` and `gradient_monitor_diagnostics(monitor)`.
- Produces: `result.nlsq_diagnostics["gradient_monitor"]` only when the monitor observed something.

- [ ] **Step 1: Write the failing tests** (append)

```python
def test_gradient_monitor_observes_without_changing_the_fit(monkeypatch):
    from nlsq.streaming.adaptive_hybrid import AdaptiveHybridStreamingOptimizer

    frequencies = []
    original = AdaptiveHybridStreamingOptimizer.fit

    def spy(self, *args, **kwargs):
        if kwargs.get("callback") is not None:
            frequencies.append(self.config.callback_frequency)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AdaptiveHybridStreamingOptimizer, "fit", spy)
    on = _fit(monkeypatch, _uniform(3), start=_POOR)
    off = _fit(
        monkeypatch,
        _uniform(3),
        start=_POOR,
        anti_degeneracy={"gradient_monitoring": {"enable": False}},
    )
    assert frequencies == [1]
    np.testing.assert_array_equal(on.parameters, off.parameters)
    np.testing.assert_array_equal(on.uncertainties, off.uncertainties)
    assert on.chi_squared == off.chi_squared
    assert on.convergence_status == off.convergence_status
    block = on.nlsq_diagnostics["gradient_monitor"]
    assert block["n_observations"] > 0
    assert block["mechanism"] == "per_iteration_gradient_ratio"
    assert "gradient_monitor" not in off.nlsq_diagnostics


def test_frozen_scaling_has_no_monitor(monkeypatch):
    seen, _, info, _ = _direct(monkeypatch, mode="constant")
    assert seen.get("callback") is None
    assert "gradient_monitor" not in info["anti_degeneracy"]


def test_monitor_that_saw_nothing_is_not_reported(monkeypatch):
    seen, _, info, _ = _direct(monkeypatch)
    assert seen["callback"] is not None
    assert "gradient_monitor" not in info["anti_degeneracy"]
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run --no-sync pytest tests/optimization/test_laminar_streaming_route.py -q -k monitor`
Expected: three failures (no callback, unfed block reported).

- [ ] **Step 3: Implement**

- Layers: do not build the monitor when `whitened_route and use_fixed_scaling`.
- `feed = whitened_route and gradient_monitor is not None`. When true, pass `callback_frequency=1` to `HybridStreamingConfig` (NLSQ's default is 10) and `callback=build_gradient_collapse_callback(gradient_monitor, half_cost_gradient(active_model_fn, x_data, y_data, chunk_size=chunk_size))` to `optimizer.fit`. When false, pass neither.
- `info`: on the whitened route write `gradient_monitor_diagnostics(gradient_monitor)` only if `gradient_monitor.history` is non-empty; other routes keep `get_diagnostics()`.
- If the on/off test shows any difference in the fit, stop and report: the spec then says to report no monitor block.

- [ ] **Step 4: Add the approved fixture argument.** Run `uv run --no-sync pytest tests/optimization/test_hybrid_streaming_constant_quantile_fallback.py -q`; expect `unexpected keyword argument 'callback'`; add `callback: Any = None,` to `_CapturingOptimizer.fit`.

- [ ] **Step 5: Run** the Step 7 command from Task 3. Expected: all pass.

- [ ] **Step 6: Commit** `fix(nlsq): feed the streaming gradient monitor`, then the graph commit.

### Task 5: Documentation

**Files:**
- Modify: `docs/source/theory/anti_degeneracy.rst:104-107, 291-318`
- Modify: `CHANGELOG.md` (under `## [Unreleased]`)

- [ ] **Step 1: Layer 1 text.** In the `averaged` bullet add: on the `laminar_flow` hybrid-streaming path the starting pair is the weighted linear least-squares solution at the starting physics; the quantile mean is kept if that solution is dependent or costlier.

- [ ] **Step 2: Coverage table.** Add the row `Hybrid streaming, laminar_flow (averaged, constant)` with layers 1 to 5: `yes`, `--`, `no term`, `observes (averaged)`, `--`.

- [ ] **Step 3: Changelog** under `### Fixed`: large `laminar_flow` fits in `averaged` and `constant` modes now stream instead of falling back (#88); weights are applied by dividing data and model by `sigma`; shear weighting is not applied on this path; uncertainties are rank-checked or reported as unknown; an iteration-limited fit reports `max_iter`; peak memory is lower than the in-memory solver's but still grows with the data.

- [ ] **Step 4: Build.** Run: `uv run --no-sync sphinx-build -W -q docs/source "$TMPDIR/docs-build"`. Expected: no warnings.

- [ ] **Step 5: Commit** `docs: describe laminar_flow streaming`.

### Task 6: Full verification

- [ ] **Step 1:** `uv run --no-sync ruff check . && uv run --no-sync ruff format --check . && uv run --no-sync mypy xpcsjax`. Expected: clean.

- [ ] **Step 2: Parallel suite**, run alone:

```bash
H1="tests/optimization/test_heterodyne_joint_escapes.py::test_individual_cmaes_escape_returns_scaling_first"
H2="tests/gui/test_worker_handle.py::test_handle_synthesizes_died_on_abnormal_exit"
H3="tests/optimization/test_fixed_parameters_integration.py::test_fixed_parameter_survives_stratified_ls_fit"
QT_QPA_PLATFORM=offscreen uv run --no-sync pytest tests -n 6 -q --no-header -W ignore -p no:cacheprovider --tb=short --deselect "$H1" --deselect "$H2" --deselect "$H3"
QT_QPA_PLATFORM=offscreen uv run --no-sync pytest "$H1" "$H2" "$H3" -q -p no:xdist
```

Expected: no failures.

- [ ] **Step 3: Forced parity:** `XPCSJAX_RUN_CHARACTERIZATION=1 XPCSJAX_RUN_ENGINE_PARITY=1 QT_QPA_PLATFORM=offscreen uv run --no-sync pytest tests/parity -q -p no:xdist`. Expected: no failures.

- [ ] **Step 4: Report** the counts, any failure by name, and ask before pushing or opening the PR.
