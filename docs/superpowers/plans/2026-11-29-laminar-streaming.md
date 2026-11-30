# laminar_flow Streaming Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Large `laminar_flow` fits in `averaged` and `constant` modes stream on NLSQ and match stratified least squares, instead of always falling back (#88).

**Architecture:** On the in-scope route xpcsjax divides data and model by `sigma`, chooses the start, calls NLSQ without `sigma`, then checks the cost and computes covariance and status itself. The pure passes live in a new module; `hybrid_streaming.py` only calls them. Every other route keeps today's code.

**Tech Stack:** Python 3.12+, JAX 0.12.1, NLSQ 0.8.1 `AdaptiveHybridStreamingOptimizer`, NumPy, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-laminar-streaming-design.md`

## Global Constraints

- jax 0.12.1 and nlsq 0.8.1 stay. NLSQ is not modified.
- In scope: plain (non-hierarchical) branch, `laminar_flow`, per-angle scaling on, mode `averaged` or `constant`, and no `group_variance_indices` while layer 3 is on. Everything else behaves as today. In-scope data whose `t1` and `t2` axes differ, or hold distinct values within `1e-15` of each other, is refused, which falls back as today.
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

1. A shared `(1, n_t, n_t)` `sigma` slab weights every angle, in the solve and in the reported chi-squared (Tasks 1 and 3).
2. The real 1.2-million-row laminar Jacobian reports uncertainties, not unknown, although the rank cutoff grows with the row count (Task 3, matching tests).
3. Angles in non-ascending loader order with uneven `sigma`: each angle gets its own (Task 3).
4. Unequal per-angle scaling bounds: the widest bounds apply, and no angle's own bound clips its frozen or tied value (Task 3).
5. A final chunk smaller than `chunk_size`, down to one row, gives the unchunked result (Task 1).

## Files

| File | Change |
|---|---|
| `xpcsjax/optimization/nlsq/strategies/hybrid_streaming_whitened.py` | New: whitening, start, guard, covariance, gradient, status |
| `xpcsjax/optimization/exceptions.py` | New `NLSQNoObservationsError` |
| `xpcsjax/optimization/nlsq/strategies/hybrid_streaming.py` | Route predicate and wiring |
| `xpcsjax/optimization/nlsq/strategies/hybrid_streaming_layers.py` | `whitened_route` flag: quantile bounds, banner, layers 4 and 5 |
| `xpcsjax/optimization/nlsq/wrapper_stratified_route.py` | Honor the strategy's status and fitted `sigma` grid |
| `tests/optimization/test_hybrid_streaming_whitened.py` | New unit tests |
| `tests/optimization/test_laminar_streaming_route.py` | New route tests |
| `tests/optimization/test_streaming_sigma.py` | Replace the refusal test |
| `tests/optimization/_hybrid_streaming_fixtures.py` | `callback` argument |
| `docs/source/theory/anti_degeneracy.rst`, `docs/source/theory/heterodyne_memory_strategy.rst`, `CHANGELOG.md` | Documentation |

---

### Task 1: Observations, whitening and starting scaling

**Files:**
- Create: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming_whitened.py`
- Modify: `xpcsjax/optimization/exceptions.py`
- Test: `tests/optimization/test_hybrid_streaming_whitened.py`

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces (`x` is `(n, 3)` `(phi_idx, t1_idx, t2_idx)`, int32 from xpcsjax but **float64 inside the model**, because NLSQ casts it; `model_fn(x_batch, *params)` returns `(n,)`, or a scalar for one row):
  - `class NLSQNoObservationsError(NLSQOptimizationError)`
  - `full_sigma_grid(sigma, phi_raw, *, n_phi: int, n_t: int) -> np.ndarray | None` returning the `(n_phi, n_t, n_t)` grid in sorted-angle order
  - `whiten_observations(x_data, y_data, sigma_grid: np.ndarray | None, *, chunk_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]` returning kept `x`, kept `y / sigma` and the `1/sigma` grid; `sigma_grid` is a `full_sigma_grid` result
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
    x_kept, y_kept, _ = hw.whiten_observations(x, y, sigma, chunk_size=4)
    np.testing.assert_array_equal(x_kept, x[[0, 3, 4, 5]])
    np.testing.assert_allclose(y_kept, [1.0, 8.0, 5.0, 6.0])
    np.testing.assert_array_equal(y, np.arange(1.0, 7.0))


def test_shared_sigma_slab_serves_every_angle():
    slab = np.arange(1.0, 101.0).reshape(1, 10, 10)
    for given in (slab, slab[0]):
        grid = hw.full_sigma_grid(given, None, n_phi=3, n_t=10)
        np.testing.assert_array_equal(grid, np.broadcast_to(slab, (3, 10, 10)))


def test_sigma_grid_follows_sorted_angles():
    sigma = np.stack([np.full((10, 10), v) for v in (3.0, 1.0, 2.0)])
    phi_raw = np.array([90.0, 0.0, 45.0])
    grid = hw.full_sigma_grid(sigma, phi_raw, n_phi=3, n_t=10)
    np.testing.assert_array_equal(grid[:, 0, 0], [1.0, 2.0, 3.0])
    assert hw.full_sigma_grid(None, phi_raw, n_phi=3, n_t=10) is None
    with pytest.raises(ValueError):
        hw.full_sigma_grid(sigma, phi_raw, n_phi=3, n_t=9)


def test_no_sigma_is_unit_weight():
    x, y = _data()
    x_kept, y_kept, inv = hw.whiten_observations(x, y, None, chunk_size=7)
    assert inv is None
    np.testing.assert_array_equal(x_kept, x)
    np.testing.assert_array_equal(y_kept, y)
    assert hw.whiten_model(_model, None) is _model


@pytest.mark.parametrize("n_rows", [6, 0])
def test_nothing_observed_raises_past_the_fallback_handler(n_rows):
    with pytest.raises(NLSQNoObservationsError):
        hw.whiten_observations(
            _rows(n_rows), np.ones(n_rows), np.full((1, 10, 10), 1e-12), chunk_size=4
        )
    caught = (ValueError, RuntimeError, MemoryError, OSError)
    assert not issubclass(NLSQNoObservationsError, caught)


@pytest.mark.parametrize("dtype", [np.int32, np.float64])  # NLSQ passes float64
def test_whiten_model_scales_by_the_grid(dtype):
    idx = _rows(5)
    x = idx.astype(dtype)
    inv = np.arange(100.0).reshape(1, 10, 10)
    weighted = hw.whiten_model(_model, inv)
    expected = np.asarray(_model(x, 0.3, 0.8, 0.2)) * inv[idx[:, 0], idx[:, 1], idx[:, 2]]
    np.testing.assert_allclose(weighted(x, 0.3, 0.8, 0.2), expected, rtol=1e-12)
    assert np.ndim(weighted(x[0], 0.3, 0.8, 0.2)) == 0
    assert np.ndim(weighted(x[:1], 0.3, 0.8, 0.2)) == 0  # the model squeezes one row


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
    # The start sits on the contrast cap with its offset refit, so the clipped
    # pair (0.2, 0.8), which keeps the unconstrained offset, costs more.
    x, _ = _data()
    p0 = [0.2, 0.8 + 0.1 * np.exp(-0.2 * x[:, 1]).mean(), 0.2]
    bounds = (np.array([0.0, 0.5, 0.0]), np.array([0.2, 1.5, 1.0]))
    start, used = _start(p0, bounds)
    assert not used
    np.testing.assert_array_equal(start, p0)


@pytest.mark.parametrize("n_rows, rate", [(20, 0.0), (1, 0.2)])
def test_dependent_columns_keep_the_start(n_rows, rate):
    x, y = _data(n_rows)  # rate 0, or a single row: the columns are dependent
    p0 = np.array([0.1, 1.0, rate])
    y = np.atleast_1d(y)  # the model squeezes a single row to a scalar
    start, used = hw.averaged_scaling_start(_model, x, y, p0, None, chunk_size=7)
    assert not used
    np.testing.assert_array_equal(start, p0)
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run --no-sync pytest tests/optimization/test_hybrid_streaming_whitened.py -q`
Expected: collection error, `cannot import name 'NLSQNoObservationsError'`.

- [ ] **Step 3: Implement the six names**

- Mask and divide in `chunk_size` slices; never build a flat per-row `sigma` array, and never modify the input arrays.
- `full_sigma_grid`: `None` stays `None`. A `(n_t, n_t)` or `(1, n_t, n_t)` slab is broadcast to every angle; any other 3-D grid goes through `data_prep.sigma_in_sorted_phi_order(sigma, phi_raw)`. A result that is not `(n_phi, n_t, n_t)` raises `ValueError`.
- The inverse grid is one array, zero where `sigma <= 1e-10`.
- `whiten_model`: move the grid to the device once, outside the closure. Inside, cast the three index columns to int32 and index with `x_batch[..., i]`. Return the base model's output shape (reshape the weight to it).
- `averaged_scaling_start`: the two columns are `model_fn(x, 1, 0, *params[2:])` and `model_fn(x, 0, 1, *params[2:])`. Accumulate the `R` factor of `[column1, column0, y]` by chunked QR; it gives the solution and the cost of any pair, `‖R[:2,:2] v − R[:2,2]‖² + R[2,2]²`. With fewer than three rows `R` is short: pad it with zero rows to `(3, 3)`. Dependent means the smallest singular value of the column-normalized `R[:2,:2]` is at most `eps * max(n, 2)` times the largest. Keep the clipped solution only if its cost is strictly lower than that of `params`, which the caller passes already inside `bounds`.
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
    "popt, start, end, reason",
    [
        ([np.nan], 100.0, 1.0, "non-finite"),
        ([1.0], 100.0, np.inf, "non-finite"),
        ([1.0], np.nan, 1.0, "non-finite"),
        ([1.0], 100.0, 100.0 * (1 + 2e-9), "exceeds"),
    ],
)
def test_bad_results_are_rejected(popt, start, end, reason):
    with pytest.raises(RuntimeError, match=f"streaming result rejected: .*{reason}"):
        hw.check_streaming_result(np.array(popt), start, end)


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


def _weighted():
    """40 noisy rows with a different weight on each, through the whitened model."""
    x, y = _noisy()
    inv = np.linspace(1.0, 3.0, 100).reshape(1, 10, 10)
    return hw.whiten_model(_model, inv), x, y * inv[x[:, 0], x[:, 1], x[:, 2]]


def _full_residual(model, x, y):
    return lambda p: jnp.asarray(y) - model(x, *p)


def test_covariance_matches_the_normal_equations():
    model, x, y = _weighted()
    p = jnp.array([0.3, 0.8, 0.2])
    J = np.asarray(jax.jacfwd(_full_residual(model, x, y))(p))
    r = np.asarray(_full_residual(model, x, y)(p))
    expected = np.linalg.inv(J.T @ J) * (r @ r) / (len(y) - 5)
    # 40 = 3 * 13 + 1: the last chunk is a single row.
    got = hw.data_covariance(model, x, y, np.asarray(p), n_params_effective=5, chunk_size=13)
    np.testing.assert_allclose(got, expected, rtol=1e-8)


def _summed(x_batch, a, b, offset):
    x = jnp.atleast_2d(x_batch)
    return jnp.squeeze(offset + (a + b) * x[:, 1])


def _root_rate(x_batch, contrast, offset, rate):
    x = jnp.atleast_2d(x_batch)
    return jnp.squeeze(offset + contrast * jnp.sqrt(rate) * x[:, 1])


@pytest.mark.parametrize(
    "case", ["dependent", "non_finite", "infinite_jacobian", "too_few_rows"]
)
def test_covariance_is_unknown_when_it_cannot_be_certified(case):
    x, y = _noisy(5 if case == "too_few_rows" else 40)
    model = {"dependent": _summed, "infinite_jacobian": _root_rate}.get(case, _model)
    # At rate 0 _root_rate has finite values and a non-finite derivative.
    p = np.array([0.3, 0.8, 0.0 if case == "infinite_jacobian" else 0.2])
    if case == "non_finite":
        y = y.copy()
        y[0] = np.nan
    got = hw.data_covariance(model, x, y, p, n_params_effective=5, chunk_size=13)
    assert got.shape == (3, 3) and np.all(np.isnan(got))


def test_chunked_gradient_matches_half_the_cost():
    model, x, y = _weighted()
    p = np.array([0.1, 1.0, 0.3])
    half_cost = lambda q: 0.5 * jnp.sum(_full_residual(model, x, y)(q) ** 2)  # noqa: E731
    got = hw.half_cost_gradient(model, x, y, chunk_size=13)(p)
    np.testing.assert_allclose(got, np.asarray(jax.grad(half_cost)(jnp.asarray(p))), rtol=1e-12)
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run --no-sync pytest tests/optimization/test_hybrid_streaming_whitened.py -q`
Expected: new tests fail with `has no attribute`.

- [ ] **Step 3: Implement the four functions**

- `check_streaming_result` messages: `streaming result rejected: non-finite parameter or cost` (parameters, start cost or end cost), and `streaming result rejected: cost <end> exceeds the start's <start>`.
- `data_covariance`: chunked `jax.jacfwd` of the residual, chunked QR to `R`, summed squared residuals as `cost`. Return NaN if any Jacobian entry or the cost is non-finite, or `n <= n_params_effective`; then NaN if `rank_deficient_covariance(R, cost=cost / 2, n_data=n, pair=None)` (from `xpcsjax.optimization.nlsq.covariance`) is not `None`; otherwise `inv(R) @ inv(R).T * cost / (n - n_params_effective)`.
- `streaming_convergence_status`: `success` → `converged`; `convergence_reason == "Maximum iterations reached"` → `max_iter`; else `failed`.

- [ ] **Step 4: Run the tests.** Expected: all pass.

- [ ] **Step 5: Commit** `feat(nlsq): certify streaming results`, then the graph commit.

### Task 3: Wire the whitened route

**Files:**
- Modify: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming.py` (mode resolution near 650-691, data preparation near 1004-1090, bounds transform near 1115, model wrapper near 1185-1215, after the solve near 1472-1496, bounds clip near 1574-1577, `info` near 1649-1710)
- Modify: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming_layers.py:101-128, 147-168, 209-226, 288-309, 486-494`
- Modify: `xpcsjax/optimization/nlsq/wrapper_stratified_route.py:389, 453`
- Test: `tests/optimization/test_laminar_streaming_route.py` (new), `tests/optimization/test_streaming_sigma.py:68-80`

**Interfaces:**
- Consumes: everything from Tasks 1 and 2; `l3_is_enabled`, defined in `strategies/hybrid_streaming_layers.py` (import it from there, beside `configure_streaming_layers`).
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
    # two solver iterations: either of the successful stops
    assert result.convergence_status in ("converged", "max_iter")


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

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import yaml
from nlsq.streaming.adaptive_hybrid import AdaptiveHybridStreamingOptimizer

import xpcsjax
from tests.optimization import _hybrid_streaming_fixtures as small
from tests.optimization import test_fixed_parameters_integration as laminar
from xpcsjax.optimization.exceptions import NLSQNoObservationsError
from xpcsjax.optimization.nlsq import data_prep, parameter_utils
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
    n_phi=None,
    seen=None,
):
    """One public fit of the tiled 1.2M-point dataset on the chosen route."""
    n_phi = n_phi or sigma.shape[0]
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
        if seen is not None:
            seen["g2"] = np.asarray(data["g2"])
        return fit_nlsq_jax(data, config, use_adapter=False)


def _spy_on_solver(monkeypatch):
    """Record what each real streaming solve receives."""
    calls = []
    original = AdaptiveHybridStreamingOptimizer.fit

    def spy(self, *args, **kwargs):
        calls.append({**kwargs, "config": self.config})
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AdaptiveHybridStreamingOptimizer, "fit", spy)
    return calls


def _assert_fitted_rows(call, sigma):
    """The solver saw every off-diagonal row above the sigma floor, once per tile."""
    x = np.asarray(call["data_source"][0]).astype(int)
    cells, counts = np.unique(x, axis=0, return_counts=True)
    off_diagonal = ~np.eye(10, dtype=bool)
    np.testing.assert_array_equal(cells, np.argwhere((sigma > 1e-10) & off_diagonal[None]))
    assert np.all(counts == 4000)


def _assert_cost_is_reported(result):
    """The solver's weighted cost is the public chi-squared."""
    assert result.streaming_diagnostics["weighted_cost"] == pytest.approx(
        result.chi_squared, rel=1e-8
    )


def _assert_matches(stream, strat, *, uncertainties=True):
    assert stream.recovery_actions == _STREAMED
    assert not stream.device_info.get("fallback_occurred")
    assert stream.convergence_status == strat.convergence_status == "converged"
    _assert_cost_is_reported(stream)
    assert stream.chi_squared == pytest.approx(strat.chi_squared, rel=1e-8)
    unc = np.asarray(strat.uncertainties)
    free = np.ones(unc.size, dtype=bool)
    free[unc.size - 5] = False  # D_offset: fixed, third of the seven physical slots
    assert np.all(np.isfinite(unc[free]) & (unc[free] > 0))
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
    calls = _spy_on_solver(monkeypatch)
    data = {}
    kwargs = {"truth": _SHEAR_OFFSET, "d_offset": 50.0, "phi_order": [4, 1, 0, 3, 2]}
    stream = _fit(monkeypatch, _uneven(5), seen=data, **kwargs)
    _assert_matches(stream, _fit(monkeypatch, _uneven(5), route="stratified", **kwargs))
    (call,) = calls
    x = np.asarray(call["data_source"][0]).astype(int)
    cells, first = np.unique(x, axis=0, return_index=True)  # one row per angle and time
    assert len(cells) == 5 * 90
    at = tuple(cells.T)
    # ``_uneven(5)`` is the ascending-phi grid, whatever order the loader used.
    np.testing.assert_allclose(
        np.asarray(call["data_source"][1])[first], data["g2"][at] / _uneven(5)[at], rtol=1e-12
    )
    # At contrast 0 and offset 1 the model is 1, so the whitened model is 1/sigma.
    weight = call["func"](cells, 0.0, 1.0, *call["p0"][2:])
    np.testing.assert_allclose(weight, 1.0 / _uneven(5)[at], rtol=1e-12)
    assert call["config"].enable_residual_weighting is False
    assert stream.nlsq_diagnostics["shear_weighting"] == "laminar_flow_inactive"


def test_rows_below_the_sigma_floor_stay_out_of_fit_and_covariance(monkeypatch):
    sigma = _uniform(3)
    rng = np.random.default_rng(7)
    sigma[rng.random(sigma.shape) < 0.05] = 0.0
    sigma[0, 0, 1] = 1e-12
    calls = _spy_on_solver(monkeypatch)
    covariance_rows = []
    original_covariance = whitened.data_covariance

    def covariance_spy(model_fn, x, y, params, **kwargs):
        covariance_rows.append(len(y))
        return original_covariance(model_fn, x, y, params, **kwargs)

    monkeypatch.setattr(whitened, "data_covariance", covariance_spy)
    stream = _fit(monkeypatch, sigma)
    strat = _fit(monkeypatch, sigma, route="stratified")
    (call,) = calls
    _assert_fitted_rows(call, sigma)
    assert covariance_rows == [len(call["data_source"][1])]
    # No uncertainty comparison: on these tiled rows stratified subtracts each
    # excluded cell once, not once per row (#93), so its count is about 5% high.
    _assert_matches(stream, strat, uncertainties=False)


def test_shared_sigma_slab_weights_the_reported_chi_squared(monkeypatch):
    # No stratified reference: it mis-gathers a shared grid (see the spec's Limits).
    stream = _fit(monkeypatch, _uneven(1), n_phi=3)
    assert stream.recovery_actions == _STREAMED
    _assert_cost_is_reported(stream)


def test_absent_sigma_reports_the_unit_weight_chi_squared(monkeypatch):
    # Only a direct caller reaches this: the public entry point fills sigma.
    stream = _fit(monkeypatch, None, n_phi=3)
    assert stream.recovery_actions == _STREAMED
    assert stream.chi_squared > 0
    _assert_cost_is_reported(stream)


def test_no_observed_row_raises_without_fallback(monkeypatch):
    calls = _spy_on_solver(monkeypatch)
    fallbacks = []
    monkeypatch.setattr(
        wrapper_module.NLSQWrapper,
        "_fit_with_stratified_least_squares",
        lambda self, *a, **k: fallbacks.append(1),
    )
    with pytest.raises(NLSQNoObservationsError):
        _fit(monkeypatch, np.full((3, 10, 10), 1e-12))
    assert calls == fallbacks == []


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


@pytest.mark.parametrize(
    "scale, cause",
    [(np.nan, "non-finite"), (np.inf, "non-finite"), (2.0, "exceeds")],
)
def test_unusable_result_falls_back_with_the_reason(monkeypatch, scale, cause):
    def reply(p0):
        x = p0.copy()
        x[2] *= scale  # D0 in the [contrast, offset, D0, ...] solver layout
        return {"x": x, "success": True, "streaming_diagnostics": {}}

    _fake_optimizer(monkeypatch, reply)
    result = _fit(monkeypatch, _uniform(3))
    assert result.recovery_actions == _STRATIFIED
    reason = result.device_info["fallback_reason"]
    assert "streaming result rejected" in reason and cause in reason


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
    assert result.recovery_actions == _STREAMED
    assert result.nlsq_diagnostics["covariance_is_placeholder"] is True
    uncertainties = np.asarray(result.uncertainties)
    assert np.isnan(uncertainties).any()
    np.testing.assert_array_equal(uncertainties[[8, 10]], 0.0)  # D_offset, beta: fixed


def _patch_expanded_bounds(monkeypatch, edit):
    """Let ``edit(lower, upper, n_angles)`` change the expanded per-angle bounds."""
    original = data_prep.expand_per_angle_parameters

    def expand(params, bounds, n_angles, n_physical, **kwargs):
        out = original(params, bounds, n_angles, n_physical, **kwargs)
        if bounds is None:
            return out
        lower, upper = (b.copy() for b in out.bounds)
        edit(lower, upper, n_angles)
        return dataclasses.replace(out, bounds=(lower, upper))

    monkeypatch.setattr(data_prep, "expand_per_angle_parameters", expand)


def _uneven_scaling_bounds(monkeypatch):
    """Give angle 0 a contrast cap and an offset floor the other angles do not share."""

    def edit(lower, upper, n_angles):
        upper[0] = 0.05
        lower[n_angles] = 1.4

    _patch_expanded_bounds(monkeypatch, edit)


def test_fixed_value_outside_its_free_bound_is_returned_unchanged(monkeypatch):
    def edit(lower, upper, n_angles):
        upper[2 * n_angles + 2] = 10.0  # D_offset is fixed at 37.5

    _patch_expanded_bounds(monkeypatch, edit)
    stream = _fit(monkeypatch, _uniform(3))
    assert stream.recovery_actions == _STREAMED
    assert stream.parameters[8] == 37.5
    _assert_cost_is_reported(stream)


def test_averaged_mode_uses_the_widest_bounds(monkeypatch):
    _uneven_scaling_bounds(monkeypatch)
    stream = _fit(monkeypatch, _uniform(3))
    _assert_matches(stream, _fit(monkeypatch, _uniform(3), route="stratified"))
    assert stream.parameters[0] > 0.05 and stream.parameters[3] < 1.4  # angle 0


@pytest.mark.parametrize("uneven_bounds", [False, True], ids=["equal", "uneven"])
def test_constant_mode_streams_the_stratified_frozen_scaling(monkeypatch, uneven_bounds):
    if uneven_bounds:
        _uneven_scaling_bounds(monkeypatch)
    calls = _spy_on_solver(monkeypatch)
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
    (call,) = calls
    _assert_fitted_rows(call, _uniform(3))
    for ours, theirs in zip(frozen["streaming"], frozen["stratified"], strict=True):
        np.testing.assert_array_equal(ours, theirs)
    # frozen values outside angle 0's own bounds survive the final clip
    assert stream.parameters[0] > 0.05 and stream.parameters[3] < 1.4
    # stratified's evaluator and the streaming one, at the same final vector
    _assert_cost_is_reported(stream)
    assert stream.chi_squared <= strat.chi_squared * (1 + 1e-8)


def _direct(monkeypatch, *, mode="auto", bounds=None, names=None, extra_ad=None, hybrid=None):
    """Call the strategy on a small dataset with a fake solver."""
    data, n_phi = small._laminar_dataset(n_phi=3, n_t=5)
    data.sigma = np.random.default_rng(7).uniform(0.01, 0.03, (n_phi, 5, 5))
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
        # layer 3 on only through the anti-degeneracy default
        {"hybrid": {"group_variance_indices": [[0, 2]]}},
    ],
    ids=["individual", "static", "custom_groups", "custom_groups_default_l3"],
)
def test_other_routes_keep_the_flat_sigma(monkeypatch, case):
    seen, _, info, data = _direct(monkeypatch, **case)
    x = np.asarray(seen["data_source"][0]).astype(int)
    np.testing.assert_array_equal(seen["data_source"][1], data.g2_flat)
    np.testing.assert_array_equal(seen["sigma"], data.sigma[x[:, 0], x[:, 1], x[:, 2]])
    assert "convergence_status" not in info


def _t2_on_its_own_axis(data):
    data.t2_flat = data.t2_flat + 0.05


def _two_times_within_the_diagonal_tolerance(data):
    for name in ("t1_flat", "t2_flat"):
        t = getattr(data, name)
        setattr(data, name, np.where(np.isclose(t, 0.2), 0.1 + 1e-16, t))


@pytest.mark.parametrize("edit", [_t2_on_its_own_axis, _two_times_within_the_diagonal_tolerance])
def test_time_axes_the_branch_cannot_index_are_refused(monkeypatch, edit):
    original = small._laminar_dataset

    def edited(**kwargs):
        data, n_phi = original(**kwargs)
        edit(data)
        return data, n_phi

    monkeypatch.setattr(small, "_laminar_dataset", edited)
    with pytest.raises(ValueError, match="one time axis"):
        _direct(monkeypatch)
```

- [ ] **Step 3: Run the new tests and see them fail**

Run: `uv run --no-sync pytest tests/optimization/test_laminar_streaming_route.py tests/optimization/test_streaming_sigma.py -q`
Expected: matching tests report `stratified_least_squares_method`; `test_other_routes_keep_the_flat_sigma` and the forced-fallback test pass already.

- [ ] **Step 4: Add the flag to `configure_streaming_layers`**

When `whitened_route`:
- both modes: quantile bounds are `(min lower, max upper)` over `bounds[:n_phi]` and `bounds[n_phi:2*n_phi]`, as `stratified_ls.py:330-338` and `389-397` do;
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

Compute it right after `per_angle_mode_actual` is resolved, before `configure_streaming_layers` is called.

Import the new module as `from xpcsjax.optimization.nlsq.strategies import hybrid_streaming_whitened as whitened` and call every pass as `whitened.<name>(...)`, so the tests can spy on them. In order, each only when `whitened_route` (items 2, 4 and 5 do no bounds work when `fit_bounds` is `None`):
1. Data: raise `ValueError("whitened streaming needs one time axis for t1 and t2")` unless `np.array_equal(t1_unique, np.unique(all_t2_data))` and `np.all(np.diff(t1_unique) > 1e-15)`; the route then falls back to stratified. This branch indexes both on the `t1` grid and drops equal indices, which then matches the stratified diagonal rule `|t1 - t2| <= 1e-15`. Skip the all-diagonal `ValueError` (`whiten_observations` raises instead). Replace the flat `sigma` gather: `grid = whitened.full_sigma_grid(getattr(stratified_data, "sigma", None), getattr(stratified_data, "phi_raw", None), n_phi=n_phi, n_t=len(t1_unique))`, call `whiten_observations`, leave `sigma = None` and still pass `sigma=sigma` to `optimizer.fit`.
2. Bounds: if the scaling pair is optimized (`not use_fixed_scaling`), replace the pair's entries of `fit_bounds` with `(min lower, max upper)` over `bounds[:n_phi]` and `bounds[n_phi:2*n_phi]` (`forward_transform_per_angle_params` takes the first angle's).
3. Model: after the fixed-parameter wrapper, `active_model_fn = whiten_model(active_model_fn, inv_sigma)`.
4. Start: clip `fit_initial_params` to `fit_bounds`. If `use_averaged_scaling`, take `fit_initial_params` from `averaged_scaling_start`. Compute `start_cost` at the vector that is passed to NLSQ.
5. Right after the solve: `raw = np.asarray(result["x"])`, then `result["x"] = np.clip(raw, *fit_bounds)`, so the cost, covariance and returned vector use one point. Then, before `finalize_covariance`: `end_cost = weighted_cost(...)` at `result["x"]`, `check_streaming_result(raw, start_cost, end_cost)` (the unclipped vector, because clipping turns an infinity into a bound), then `result["pcov"] = data_covariance(...)` with `n_params_effective = 2 * n_phi + _n_phys_free` if `use_averaged_scaling`, else the length of `result["x"]`.
6. Skip the final `np.clip(popt, lower_bounds, upper_bounds)`. The solver vector is already inside its bounds; clipping the expanded vector would break the pair's tie, move a frozen value, or change a fixed value that lies outside its bound. Keep the `lower_bounds, upper_bounds = bounds` unpacking in that block, because the bound-stuck check below uses both names. Other routes keep the clip.
7. `info`: set `convergence_status = whitened.streaming_convergence_status(result)` and `convergence_reason` from `result`, add the four diagnostics keys, never set `info["status"]`. The averaged `method` is `weighted_least_squares_start` when that pair was used, else `quantile_estimation_averaged`.

- [ ] **Step 6: Honor the status and grid** in `wrapper_stratified_route.py`. Only the whitened route sets `info["convergence_status"]`.

Before `_create_stratified_chunks` (line 389; add `import copy`), because the evaluator mis-gathers a `sigma` shared by all angles and masks every residual when `sigma` is `None`:

```python
residual_data = stratified_data
if "convergence_status" in info:
    grid = getattr(stratified_data, "sigma", None)
    if grid is None:  # the solve used unit weights
        n_t = len(np.unique(stratified_data.t1_flat))
        grid = np.ones((n_t, n_t))
    grid = np.asarray(grid)
    residual_data = copy.copy(stratified_data)
    residual_data.sigma = np.broadcast_to(grid, (n_angles, *grid.shape[-2:]))
chunked_data = wrapper._create_stratified_chunks(residual_data, target_chunk_size)
```

At line 453:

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
    calls = _spy_on_solver(monkeypatch)
    on = _fit(monkeypatch, _uniform(3), start=_POOR)
    off = _fit(
        monkeypatch,
        _uniform(3),
        start=_POOR,
        anti_degeneracy={"gradient_monitoring": {"enable": False}},
    )
    assert on.recovery_actions == off.recovery_actions == _STREAMED
    watched, unwatched = calls
    assert watched["config"].callback_frequency == 1
    assert watched.get("callback") is not None and unwatched.get("callback") is None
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
- Modify: `docs/source/theory/heterodyne_memory_strategy.rst:191-214`
- Modify: `CHANGELOG.md` (under `## [Unreleased]`)

- [ ] **Step 1: Layer 1 text.** In the `averaged` bullet add: on the `laminar_flow` hybrid-streaming path the starting pair is the weighted linear least-squares solution at the starting physics; the quantile mean is kept if that solution is dependent or costlier.

- [ ] **Step 2: Coverage table.** Add the row `Hybrid streaming, laminar_flow (averaged, constant)` with layers 1 to 5: `yes`, `--`, `no term`, `observes (averaged)`, `--`.

- [ ] **Step 3: Memory strategy page.** Replace the statement that a weighted `laminar_flow` streaming solve is always refused: eligible `averaged` and `constant` fits stream with data and model divided by `sigma`, and fall back to stratified least squares if the result is rejected; `individual` mode, static modes and custom group indices still fall back as before.

- [ ] **Step 4: Changelog** under `### Fixed`: eligible large `laminar_flow` fits in `averaged` and `constant` modes now stream instead of falling back (#88); weights are applied by dividing data and model by `sigma`; shear weighting is not applied on this path; uncertainties are rank-checked or reported as unknown; an iteration-limited fit reports `max_iter`; peak memory is lower than the in-memory solver's but still grows with the data.

- [ ] **Step 5: Build.** Run: `uv run --no-sync sphinx-build -W -q docs/source "$TMPDIR/docs-build"`. Expected: no warnings.

- [ ] **Step 6: Commit** `docs: describe laminar_flow streaming`.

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
