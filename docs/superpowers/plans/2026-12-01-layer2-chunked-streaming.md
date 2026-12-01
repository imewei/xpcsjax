# Layer-2 Streaming in Chunks (#98) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Layer-2 streaming bounds the memory of its loss, gradient and Hessian, reports no uncertainties for a nearly
singular fit, and the stratified streaming route refuses `t1`/`t2` columns that hold different times.

**Architecture:** A new model-agnostic module accumulates a per-chunk data term and applies the penalty once; the
layer-2 branch of `hybrid_streaming.py` calls it behind the same two optimizer callbacks. The out-of-core rank check
moves to `covariance.py` and decides the layer-2 covariance. One time-column check runs at the start of the strategy
function and raises a new error type that no handler catches.

**Tech Stack:** Python 3.12+, JAX 0.12.1, NLSQ 0.8.1, pytest via `uv run`.

**Spec:** `docs/superpowers/specs/2026-12-01-layer2-chunked-streaming-design.md` (approved 2026-12-01). #104
(`two_component`) is a separate plan.

## Global Constraints

- Branch `fix/layer2-chunked-streaming` from `origin/main`, after PR #107 has merged. Line numbers below are from
  `2360b91`; locate code by name.
- Chunk size is the existing streaming `chunk_size` setting (default 10,000 rows).
- `HierarchicalOptimizer` is unchanged. No new optimizer, objective or dependency; `jax` 0.12.1 and `nlsq` 0.8.1 stay.
- Covariance stays `2 * s2 * inverse(H)` with today's degrees of freedom. A Hessian that is non-finite, not
  positive-definite or numerically rank-deficient gives NaN with `covariance_is_placeholder=True`. No pseudo-inverse.
- The new error subclasses `NLSQOptimizationError` only (never `ValueError`, `RuntimeError`, `TypeError`, `OSError`,
  `MemoryError` or `AttributeError`), its message contains "one time axis", and no handler changes.
- Only two existing tests change (Tasks 1 and 4, both approved). If another existing test needs a change, or any
  tolerance would have to be loosened, stop and ask the user.
- The final forward pass in `wrapper_stratified_route.py`, the input data and the residual vector stay in memory.
- Never run two pytest processes at once. Run many files with `-n 6`, never `-n auto` (so no `make verify`), and
  keep the three heavy nodes of the Makefile's `HEAVY_NODES` out of parallel runs (`make test-heavy-serial`).
- Run `graphify query "<question>"` before grepping source; include this in every subagent prompt.
- Commits: conventional, imperative, lowercase after the colon, no period, subject at most 50 characters, body says why,
  wrapped at 72, no AI attribution. Stage explicit paths (`git add -f` under `docs/superpowers`). After code commits run
  `graphify update .` and commit the `graphify-out` files as `chore(graphify): refresh code graph`.

## Review Focus

1. The last chunk holds one row and the model squeezes it to a scalar: sums stay correct (Task 2).
2. A whole chunk has no usable sigma: it adds zero, with no NaN in value or derivatives (Task 2).
3. Shear weights change between outer iterations: each evaluation uses the new table, not one fixed at compile time
   (Task 2).
4. A held physical value with a singular Hessian: the held uncertainty stays zero, free ones are NaN (Task 3).
5. Chunk-only input whose chunks each hold differing time sets, equal overall: it fits (Task 1).

---

### Task 1: Refuse differing time columns on the streaming route

**Files:**
- Modify: `xpcsjax/optimization/exceptions.py` (after `NLSQNoObservationsError`)
- Modify: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming.py` (`fit_with_stratified_hybrid_streaming`: the
  start of the function, its docstring, and the whitened guard further down)
- Create: `tests/optimization/test_streaming_time_axes.py`
- Modify: `tests/optimization/test_laminar_streaming_route.py` (`test_time_axes_the_branch_cannot_index_are_refused`)
- Modify: `docs/source/theory/heterodyne_memory_strategy.rst` (about lines 211-229), `CHANGELOG.md`

**Interfaces:**
- Produces: `class NLSQTimeAxisError(NLSQOptimizationError)` in `xpcsjax.optimization.exceptions`.
- Produces (test helper used by Task 3): `_layer2_fit(data, n_phi, resolved=None) -> (popt, pcov, info)` and the
  arrays `_PHYSICS`, `_LOWER`, `_UPPER`.
- Produces (test helpers used by Task 4): `_flat_rows(shift=0.5 * DT) -> dict` and
  `_streaming_config(**nlsq) -> ConfigManager`.

- [ ] **Step 0: Create the branch and commit the spec and this plan**

```bash
git fetch origin && git switch -c fix/layer2-chunked-streaming origin/main
git add -f docs/superpowers/specs/2026-12-01-layer2-chunked-streaming-design.md \
  docs/superpowers/plans/2026-12-01-layer2-chunked-streaming.md
git commit -m "docs: add layer 2 chunked streaming plan"
```

- [ ] **Step 1: Write the failing tests** in `tests/optimization/test_streaming_time_axes.py`

```python
"""Streaming refuses input whose t1 and t2 columns hold different times (#98)."""

import logging
import pickle
import types
from concurrent.futures import Future

import numpy as np
import pytest

from tests.optimization import _hybrid_streaming_fixtures as small
from tests.optimization import test_observed_row_count as rows
from tests.optimization.test_fixed_parameters_integration import (
    DT,
    L,
    Q,
    _config,
    _synthetic_data,
)
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.exceptions import NLSQTimeAxisError
from xpcsjax.optimization.nlsq import multistart
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.adapter import NLSQAdapter
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax, fit_nlsq_multistart
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.progress import MultiStartProgressTracker
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs

# D0, alpha, D_offset, gamma_dot_t0, beta, gamma_dot_t_offset, phi0
_PHYSICS = np.array([1000.0, 0.9, 5.0, 0.5, 0.0, 0.0, 45.0])
_LOWER = np.array([1.0, 0.1, 0.0, 0.0, -1.0, -1.0, 0.0])
_UPPER = np.array([1e5, 2.0, 100.0, 100.0, 1.0, 1.0, 360.0])
# individual scaling with layer 2 off: the plain optimizer call
_PLAIN = (
    {
        "per_angle_mode": "individual",
        "hierarchical": {"enable": False},
        "regularization": {"enable": False},
    },
    True,
    "hybrid_streaming_optimizer_method",
)


def _layer2_fit(data, n_phi, resolved=None):
    return hs.fit_with_stratified_hybrid_streaming(
        stratified_data=data,
        per_angle_scaling=True,
        physical_param_names=small._PHYSICAL_NAMES,
        initial_params=np.concatenate([np.full(n_phi, 0.3), np.full(n_phi, 1.0), _PHYSICS]),
        bounds=(
            np.concatenate([np.zeros(n_phi), np.full(n_phi, 0.5), _LOWER]),
            np.concatenate([np.ones(n_phi), np.full(n_phi, 1.5), _UPPER]),
        ),
        logger=logging.getLogger(__name__),
        resolved_physical=resolved,
        hybrid_config={
            "warmup_iterations": 2,
            "max_warmup_iterations": 3,
            "gauss_newton_max_iterations": 2,
            "verbose": 0,
        },
        anti_degeneracy_config={
            "per_angle_mode": "individual",
            "hierarchical": {"enable": True, "max_outer_iterations": 1},
            "regularization": {"enable": False},
            "gradient_monitoring": {"enable": False},
        },
    )


def _forbid_fallback(monkeypatch):
    def fallback(*args, **kwargs):
        raise AssertionError("stratified least squares must not run")

    monkeypatch.setattr(
        wrapper_module.NLSQWrapper, "_fit_with_stratified_least_squares", fallback
    )


# a chunk size the optimizer configuration refuses: the time check must still come first
@pytest.mark.parametrize("override", [{}, {"chunk_size": 0}], ids=["valid", "bad_config"])
@pytest.mark.parametrize("branch", ["whitened", "layer2", "plain"])
def test_every_streaming_branch_refuses_differing_time_columns(monkeypatch, branch, override):
    monkeypatch.setitem(rows._ROUTES, "plain", _PLAIN)
    real = wrapper_module.fit_with_stratified_hybrid_streaming

    def shifted(**kwargs):
        data = kwargs["stratified_data"]
        data.t2_flat = data.t2_flat + 0.5 * DT
        kwargs["hybrid_config"] = {**(kwargs.get("hybrid_config") or {}), **override}
        return real(**kwargs)

    monkeypatch.setattr(wrapper_module, "fit_with_stratified_hybrid_streaming", shifted)
    _forbid_fallback(monkeypatch)
    with pytest.raises(NLSQTimeAxisError, match="one time axis"):
        rows._fit(monkeypatch, branch, rows._masked_sigma(), n_tile=1)


@pytest.mark.parametrize("branch", ["whitened", "layer2"])
def test_equal_time_columns_fit_with_only_the_upper_triangle(monkeypatch, branch):
    sigma = rows._masked_sigma()
    row, col = np.tril_indices(sigma.shape[-1], -1)
    sigma[:, row, col] = np.inf
    rows._fit(monkeypatch, branch, sigma, n_tile=1)  # asserts the streaming route ran


def _flat_rows(shift=0.5 * DT):
    """A public data dict of 1,000,200 hand-built rows, enough for the streaming route."""
    raw = _synthetic_data("laminar_flow", n_t=10, n_phi=3)
    t = np.arange(1, 11) * DT
    phi, t1, t2 = (
        np.tile(a.ravel(), 3334) for a in np.meshgrid(raw["phi"], t, t, indexing="ij")
    )
    return {
        **raw,
        "phi_flat": phi,
        "t1_flat": t1,
        "t2_flat": t2 + shift,
        "g2_flat": np.tile(np.asarray(raw["g2"]).ravel(), 3334),
        "q": Q,
        "L": L,
        "dt": DT,
    }


def _streaming_config(**nlsq):
    block = {
        "anti_degeneracy": {"per_angle_mode": "auto"},
        "use_streaming": True,
        "hybrid_streaming": {"enable": True, "enable_checkpoints": False},
        **nlsq,
    }
    optimization = {"nlsq": block, "stratification": {"enabled": False}}
    return ConfigManager(
        config_override=_config("laminar_flow", extra_top={"optimization": optimization})
    )


@pytest.mark.parametrize("entry", ["no_adapter", "adapter_failure", "multistart"])
def test_public_fit_raises_instead_of_falling_back(monkeypatch, entry):
    standard = StrategyDecision(
        strategy=NLSQStrategy.STANDARD,
        threshold_gb=1000.0,
        index_memory_gb=0.001,
        peak_memory_gb=0.001,
        reason="forced",
    )
    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: standard)
    _forbid_fallback(monkeypatch)
    adapter_calls = []
    if entry == "adapter_failure":

        def broken(*args, **kwargs):
            adapter_calls.append(1)
            raise RuntimeError("adapter down")

        monkeypatch.setattr(NLSQAdapter, "fit", broken)

    with pytest.raises(NLSQTimeAxisError, match="one time axis"):
        if entry == "multistart":
            multi_start = {
                "enable": True,
                "n_starts": 2,
                "n_workers": 1,
                "use_screening": False,
            }
            fit_nlsq_multistart(_flat_rows(), _streaming_config(multi_start=multi_start))
        else:
            fit_nlsq_jax(
                _flat_rows(), _streaming_config(), use_adapter=entry == "adapter_failure"
            )
    assert adapter_calls == ([1] if entry == "adapter_failure" else [])


class _InProcessExecutor:
    """Stands in for the process pool: runs each task at submit time."""

    def __init__(self, **kwargs):
        pass

    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except NLSQTimeAxisError as error:
            future.set_exception(error)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def test_pool_runner_raises_without_a_sequential_retry(monkeypatch):
    calls = []

    def refuse(idx, start):
        calls.append(idx)
        raise NLSQTimeAxisError("one time axis")

    monkeypatch.setattr(multistart, "ProcessPoolExecutor", _InProcessExecutor)
    with (
        MultiStartProgressTracker(n_starts=3, enable_progress_bar=False, verbose=0) as progress,
        pytest.raises(NLSQTimeAxisError),
    ):
        multistart._run_parallel_with_progress(refuse, np.zeros((3, 2)), 2, progress)
    assert calls == [0, 1, 2]  # one submit per start, no sequential retry

    copy = pickle.loads(pickle.dumps(NLSQTimeAxisError("one time axis")))
    assert type(copy) is NLSQTimeAxisError and "one time axis" in str(copy)


def _chunk_only(shift):
    """Two chunks whose own t1 and t2 sets differ; ``shift=0`` keeps the overall sets equal."""
    data, n_phi = small._laminar_dataset()
    upper = data.t1_flat < data.t2_flat
    meta = {"q": data.q, "L": data.L, "dt": data.dt}
    chunks = [
        types.SimpleNamespace(
            phi=data.phi_flat[m],
            t1=data.t1_flat[m],
            t2=data.t2_flat[m] + shift,
            g2=data.g2_flat[m],
            **meta,
        )
        for m in (upper, ~upper)
    ]
    return types.SimpleNamespace(chunks=chunks, **meta), n_phi


def test_chunk_only_input_is_checked_over_all_its_rows():
    popt, _, _ = _layer2_fit(*_chunk_only(0.0))
    assert np.all(np.isfinite(popt))
    with pytest.raises(NLSQTimeAxisError, match="one time axis"):
        _layer2_fit(*_chunk_only(0.05))
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/optimization/test_streaming_time_axes.py -q`
Expected: collection ERROR, `cannot import name 'NLSQTimeAxisError'`.

- [ ] **Step 3: Add `NLSQTimeAxisError(NLSQOptimizationError)`** to `exceptions.py`, no body beyond a docstring that
  says why it is not a `ValueError`: no handler between the strategy and the caller may turn it into a fallback or a
  failed result. Run the tests again. Expected: the refusing, public and chunk-only tests FAIL; the pool and
  upper-triangle tests pass.

- [ ] **Step 4: Add the check** at the start of `fit_with_stratified_hybrid_streaming`, right after the
  `HYBRID_STREAMING_AVAILABLE` guard and before the configuration is read, so that no configuration error, branch
  choice or mask can come first (the route turns a `ValueError` into a stratified least-squares fit). Move the block
  that collects `all_phi`, `all_t1` and `all_t2` from `chunks` or `*_flat` (today just before `phi_unique`) up to
  there, and raise unless `np.array_equal(np.unique(all_t1), np.unique(all_t2))`. Message:
  `streaming needs one time axis for t1 and t2: they hold different times`. Later code keeps using the collected
  lists. In the whitened guard further down, drop the now-redundant axis comparison and keep
  `if whitened_route and not np.all(np.diff(t1_unique) > 1e-15): raise ValueError("whitened streaming needs one time axis for t1 and t2")`.
  In the docstring's `Raises`, add `NLSQTimeAxisError` (the two columns hold different times), and make the
  `ValueError` entry say "two times lie within 1e-15 of each other" instead of "do not share one time axis".

- [ ] **Step 5: Change the one approved case** in `test_laminar_streaming_route.py`: parametrize
  `("edit", "error")` with `(_t2_on_its_own_axis, NLSQTimeAxisError)` and
  `(_two_times_within_the_diagonal_tolerance, ValueError)`, and use `pytest.raises(error, match="one time axis")`.

- [ ] **Step 6: Run** `uv run pytest tests/optimization/test_streaming_time_axes.py tests/optimization/test_laminar_streaming_route.py -q`
Expected: all PASS.

- [ ] **Step 7: Run every test file that reaches the strategy**:

```bash
uv run pytest -n 6 $(grep -rlE "fit_with_stratified_hybrid_streaming|use_streaming|hybrid_streaming" tests --include='test_*.py') -q \
  --deselect tests/optimization/test_heterodyne_joint_escapes.py::test_individual_cmaes_escape_returns_scaling_first \
  --deselect tests/gui/test_worker_handle.py::test_handle_synthesizes_died_on_abnormal_exit \
  --deselect tests/optimization/test_fixed_parameters_integration.py::test_fixed_parameter_survives_stratified_ls_fit
make test-heavy-serial
```

  Expected: all PASS. A failure from differing time columns in another existing test goes to the user, not into an edit.

- [ ] **Step 8: Update the docs.** In `heterodyne_memory_strategy.rst`: on every branch, `t1` and `t2` columns that
  hold different times raise `NLSQTimeAxisError` with no fallback; equal columns with two times within 1e-15 are still
  refused by the whitened route and fall back; remove "and unequal time axes" from the list of solves that fall back.
  In `CHANGELOG.md` under Unreleased/Fixed: "**Streaming refuses `t1` and `t2` columns that hold different times**
  (#98). The stratified streaming route built its time grid from `t1` alone, so such rows were moved or dropped. It now
  raises `NLSQTimeAxisError`, which is not a `ValueError`, with no fallback."

- [ ] **Step 9: Commit** (then graph refresh commit)

```bash
git add xpcsjax/optimization/exceptions.py xpcsjax/optimization/nlsq/strategies/hybrid_streaming.py \
  tests/optimization/test_streaming_time_axes.py tests/optimization/test_laminar_streaming_route.py \
  docs/source/theory/heterodyne_memory_strategy.rst CHANGELOG.md
git commit -m "fix(nlsq): refuse differing streaming time columns"
```

---

### Task 2: Chunked value, gradient and Hessian

**Files:**
- Create: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming_chunked.py`
- Create: `tests/optimization/test_layer2_chunked.py`

**Interfaces:**
- Produces:

```python
class ChunkedObjective:
    n_rows: int  # len(rows[0])
    def __init__(
        self,
        data_term: Callable[[jax.Array, tuple[Any, ...], Any], jax.Array],  # (params, rows, aux) -> sum over rows
        rows: tuple[np.ndarray | None, ...],
        *,
        chunk_size: int,
        penalty: Callable[[jax.Array, jax.Array], jax.Array] | None = None,  # R(params, S)
    ) -> None: ...
    def value_and_grad(self, params: Any, aux: Any = None) -> tuple[jax.Array, jax.Array]: ...
    def hessian(self, params: Any, aux: Any = None) -> np.ndarray: ...
```

- [ ] **Step 1: Write the failing test**

```python
"""Layer 2 computes its loss, gradient and Hessian in chunks (#98)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.optimization.nlsq.adaptive_regularization import (
    AdaptiveRegularizationConfig,
    AdaptiveRegularizer,
)
from xpcsjax.optimization.nlsq.strategies import hybrid_streaming as hs
from xpcsjax.optimization.nlsq.strategies.hybrid_streaming_chunked import ChunkedObjective

_TIMES = jnp.linspace(0.1, 1.0, 10)


def _term(params, rows, weights):
    x, y, sigma = rows
    phi = x[:, 0]
    decay = jnp.exp(-2.0 * params[6] * _TIMES[x[:, 1]])
    model = (params[3:6][phi] + params[:3][phi] * decay).squeeze()  # as the real model does
    residuals = hs._sigma_weighted_residuals(y - model, sigma)
    return jnp.sum(weights[phi] * residuals**2)


def _rows():
    """97 rows: six chunks of 16 and one of a single row."""
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.integers(0, 3, 97), rng.integers(0, 10, 97)]).astype(np.int32)
    sigma = rng.uniform(0.5, 1.5, 97)
    sigma[16:32] = 0.0  # one whole chunk without a usable sigma
    sigma[3], sigma[40] = 0.0, np.nan
    return x, rng.uniform(0.9, 1.5, 97), sigma


@pytest.mark.parametrize("mode", ["relative", "absolute", None])
def test_chunked_derivatives_equal_the_full_data_ones(mode):
    rows = _rows()
    n = len(rows[1])
    penalty = None
    if mode:
        regularizer = AdaptiveRegularizer(
            AdaptiveRegularizationConfig(mode=mode, auto_tune_lambda=False, lambda_base=10.0),
            n_phi=3,
            n_optimized=6,
        )

        def penalty(p, s):
            return regularizer.compute_regularization_jax(p, s / n, n)

    objective = ChunkedObjective(_term, rows, chunk_size=16, penalty=penalty)
    assert objective.n_rows == 97

    def full(p, weights):
        total = _term(p, rows, weights)
        return total if penalty is None else total + penalty(p, total)

    params = jnp.array([0.2, 0.35, 0.5, 0.9, 1.05, 1.2, 0.7])
    for weights in (jnp.array([0.5, 1.0, 1.5]), jnp.array([1.4, 0.9, 0.7])):
        value, grad = objective.value_and_grad(params, weights)
        got = (value, grad, objective.hessian(params, weights))
        want = (
            full(params, weights),
            jax.grad(full)(params, weights),
            jax.hessian(full)(params, weights),
        )
        for g, w in zip(got, want, strict=True):
            atol = 1e-12 * float(jnp.max(jnp.abs(w)))
            np.testing.assert_allclose(g, w, rtol=1e-10, atol=atol)


def test_chunks_stay_compiled_when_the_caller_disabled_jit():
    traces = []

    def term(params, rows, aux):
        traces.append(1)  # a compiled function runs this only while it is traced
        return jnp.sum((rows[0] * params[0]) ** 2)

    objective = ChunkedObjective(term, (np.arange(64.0),), chunk_size=16)
    def both():
        objective.value_and_grad(jnp.ones(1))
        objective.hessian(jnp.ones(1))

    with jax.disable_jit():  # as jaxopt's line search calls the loss
        both()
        first = len(traces)
        both()

    assert len(traces) == first  # the second pass reuses the compiled functions
```

- [ ] **Step 2: Run** `uv run pytest tests/optimization/test_layer2_chunked.py -q`
Expected: collection ERROR, no module `hybrid_streaming_chunked`.

- [ ] **Step 3: Implement `ChunkedObjective`** with the interface above. Rules the test cannot fully show:
  - `__init__` compiles the per-chunk functions with `jax.jit` (called through the `jax` module, not at import time).
  - A chunk is `jax.tree.map(lambda a: a[i : i + chunk_size], rows)`, which keeps `None` entries. Chunks are added in
    a Python loop, outside any compiled or differentiated function.
  - The per-chunk Hessian is `jax.hessian(lambda q: data_term(q, chunk, aux))(params)`: attribute lookup on `jax`, a
    one-argument function (`test_hybrid_streaming_singular_hessian.py` replaces `jax.hessian` that way).
  - Decorate both methods with `jax.disable_jit(False)`. jaxopt's line search calls the loss with compilation
    disabled, and every chunk then runs op by op: measured on 900,180 rows at the default chunk size, 8.4 s per
    evaluation against 0.2 s compiled.
  - Wait for each chunk's result (`jax.block_until_ready`) before dispatching the next, in `value_and_grad` and in
    `hessian`: asynchronous dispatch would otherwise hold several chunks' buffers at once.
  - The per-chunk Hessian is compiled in `__init__` with `jax.jit` too, with the `jax.hessian` lookup inside the
    compiled function.
  - With a penalty, `F(p, S) = S + R(p, S)`: gradient `F_p + F_S * grad(S)`; Hessian `J.T @ M @ J + F_S * hess(S)`,
    where `J = vstack([eye(n), grad(S)])` and `M` is the Hessian of `F` in `z = append(p, S)`. The penalty is evaluated
    once per call. Without one, return `S`, `grad(S)` and `hess(S)`.

- [ ] **Step 4: Run** `uv run pytest tests/optimization/test_layer2_chunked.py -q`. Expected: 4 passed.

- [ ] **Step 5: Commit** (then graph refresh commit)

```bash
git add xpcsjax/optimization/nlsq/strategies/hybrid_streaming_chunked.py tests/optimization/test_layer2_chunked.py
git commit -m "feat(nlsq): add chunked streaming derivatives"
```

---

### Task 3: One rank check for the layer-2 covariance

**Files:**
- Modify: `xpcsjax/optimization/nlsq/covariance.py`
- Modify: `xpcsjax/optimization/nlsq/strategies/out_of_core.py` (remove `_inverse_normal_matrix`, import it)
- Modify: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming.py` (layer-2 covariance block)
- Modify: `tests/optimization/test_layer2_chunked.py`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `_layer2_fit`, `_PHYSICS`, `_LOWER`, `_UPPER` from `tests.optimization.test_streaming_time_axes` (Task 1).
- Produces: `_inverse_normal_matrix(matrix: np.ndarray, count: int) -> np.ndarray | None` in `covariance.py`, moved
  unchanged and still importable as `out_of_core._inverse_normal_matrix` (two existing tests use that name).
- Produces: `hessian_covariance(hessian: np.ndarray, s2: float, count: int) -> np.ndarray | None` in `covariance.py`.

- [ ] **Step 1: Add the failing tests** to `test_layer2_chunked.py` (put the imports at the top of the file)

```python
from tests.optimization import _hybrid_streaming_fixtures as small
from tests.optimization.test_streaming_time_axes import _LOWER, _PHYSICS, _UPPER, _layer2_fit
from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer
from xpcsjax.optimization.nlsq.parameter_utils import ResolvedPhysicalParameters


def _patch_hessian(monkeypatch, matrix):
    monkeypatch.setattr(hs.jax, "hessian", lambda fn: lambda p: jnp.asarray(matrix(p.shape[0])))


def _nearly_singular(n):
    m = np.eye(n)
    m[0, 1] = m[1, 0] = 1.0 - 1e-15
    return m


def _non_finite(n):
    m = np.eye(n)
    m[0, 0] = np.inf
    return m


@pytest.mark.parametrize("matrix", [_nearly_singular, _non_finite])
def test_unusable_hessian_gives_a_placeholder(monkeypatch, matrix):
    _patch_hessian(monkeypatch, matrix)
    _, pcov, info = _layer2_fit(*small._laminar_dataset())
    assert np.all(np.isnan(pcov))
    assert info["covariance_is_placeholder"] is True


def test_well_conditioned_hessian_gives_the_covariance(monkeypatch):
    def matrix(n):
        m = 4.0 * np.eye(n)
        m[0, 1] = m[1, 0] = 1.0
        return m

    _patch_hessian(monkeypatch, matrix)
    seen = {}
    real_fit = HierarchicalOptimizer.fit

    def spy(self, *args, **kwargs):
        seen["result"] = real_fit(self, *args, **kwargs)
        return seen["result"]

    monkeypatch.setattr(HierarchicalOptimizer, "fit", spy)
    popt, pcov, info = _layer2_fit(*small._laminar_dataset())
    s2 = seen["result"].fun / (80 - 15)  # 4 angles x 20 rows, 15 parameters
    np.testing.assert_allclose(pcov, 2.0 * s2 * np.linalg.inv(matrix(popt.size)), rtol=1e-12)
    assert info["covariance_is_placeholder"] is False


def test_held_value_keeps_zero_uncertainty_when_the_hessian_is_singular(monkeypatch):
    held = ResolvedPhysicalParameters(
        physical_names=small._PHYSICAL_NAMES,
        values_full=_PHYSICS,
        lower_full=_LOWER,
        upper_full=_UPPER,
        free_mask=np.array([True, True, False, True, True, True, True]),  # D_offset held
    )
    _patch_hessian(monkeypatch, lambda n: np.zeros((n, n)))
    popt, pcov, info = _layer2_fit(*small._laminar_dataset(), resolved=held)
    index = 2 * 4 + 2
    others = np.delete(np.arange(popt.size), index)
    assert popt[index] == 5.0
    assert np.all(pcov[index] == 0.0) and np.all(pcov[:, index] == 0.0)
    assert np.all(np.isnan(pcov[np.ix_(others, others)]))
    assert info["covariance_is_placeholder"] is True
```

- [ ] **Step 2: Run** `uv run pytest tests/optimization/test_layer2_chunked.py -q`
Expected: only `test_unusable_hessian_gives_a_placeholder[_nearly_singular]` FAILS (finite covariance today).

- [ ] **Step 3: Move `_inverse_normal_matrix`** to `covariance.py` and import it in `out_of_core.py`.

- [ ] **Step 4: Implement `hessian_covariance`**: return `None` for a non-finite `hessian`; symmetrize
  (`0.5 * (H + H.T)`); apply `_inverse_normal_matrix(sym, count)`; return `2.0 * s2 * inverse`, or `None` when the
  check fails or the result is not finite.

- [ ] **Step 5: Use it in the layer-2 block**, replacing the smallest-eigenvalue test and `np.linalg.inv`, with
  `count=len(y_data)` (rows accumulated, not the observed count used for `s2`). Import `hessian_covariance` at the top
  of `hybrid_streaming.py` and call it by that name (a Task 4 test wraps it there). `None` takes today's singular
  branch; keep the words "Singular Hessian" in its error log, which an existing test reads, and say there that the
  covariance is a NaN placeholder (today's text says "identity").

- [ ] **Step 6: Run** `uv run pytest tests/optimization/test_layer2_chunked.py tests/optimization/test_hybrid_streaming_singular_hessian.py tests/optimization/test_count_and_sigma_gaps.py tests/optimization/test_out_of_core_scaling.py tests/optimization/test_observed_row_count.py -q`
Expected: all PASS.

- [ ] **Step 7: Add to `CHANGELOG.md`** under Unreleased/Fixed: "**Layer 2 reports unknown uncertainties for a nearly
  singular Hessian** (#98): the rank check of the out-of-core route replaces the smallest-eigenvalue test. Some fits
  that showed finite uncertainties now show NaN, marked as a placeholder."

- [ ] **Step 8: Commit** (then graph refresh commit)

```bash
git add xpcsjax/optimization/nlsq/covariance.py xpcsjax/optimization/nlsq/strategies/out_of_core.py \
  xpcsjax/optimization/nlsq/strategies/hybrid_streaming.py tests/optimization/test_layer2_chunked.py CHANGELOG.md
git commit -m "fix(nlsq): rank-check the layer 2 covariance"
```

---

### Task 4: Layer 2 evaluates in chunks

**Files:**
- Modify: `xpcsjax/optimization/nlsq/strategies/hybrid_streaming.py` (layer-2 block, `_LAYER2_NOT_STREAMED`, `info`)
- Modify: `xpcsjax/optimization/nlsq/wrapper_stratified_route.py` (the `not_streamed_reason` block, about lines 508-513)
- Modify: `tests/optimization/test_layer2_chunked.py`, `tests/optimization/test_layer2_not_streamed.py`
- Modify: `docs/source/theory/heterodyne_memory_strategy.rst` (about lines 232-234), `CHANGELOG.md`

**Interfaces:**
- Consumes: `ChunkedObjective` (Task 2), `hessian_covariance` (Task 3), `_flat_rows` and `_streaming_config`
  (Task 1). The formula test also wraps `hs.configure_streaming_layers` and `hs.hessian_covariance` by name and takes
  the compiled function named `model_fn_pointwise`: keep those names.
- Produces: no `data_streamed` / `not_streamed_reason` keys anywhere.

- [ ] **Step 1: Add the tests** to `test_layer2_chunked.py` (put the imports at the top)

```python
import math
import re

from tests.optimization import test_observed_row_count as observed
from tests.optimization import test_streaming_time_axes as axes
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq import wrapper_stratified_route
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision

_HIERARCHICAL = {
    "enable": True,
    "max_outer_iterations": 1,
    "physical_max_iterations": 3,
    "per_angle_max_iterations": 3,
}


def _mostly_diagonal_rows():
    """1,000,200 public rows, 5,400 of them off the diagonal.

    The public size gate counts every row; layer 2 drops the diagonal ones.
    """
    data = axes._flat_rows(shift=0.0)
    # as package-built stratified data does; without them the result step cuts a chunk with a missing angle
    data["chunk_sizes"] = [100_200] * 9 + [98_400]
    moved = np.flatnonzero(data["t1_flat"] != data["t2_flat"])[5400:]
    data["t2_flat"][moved] = data["t1_flat"][moved]
    return data


def test_a_public_fit_compiles_nothing_larger_than_a_chunk(monkeypatch):
    chunk = 64
    phase, records, info = [None], [], {}
    real_jit = jax.jit

    class Recorded:
        """A compiled function that notes the longest axis and the row count of each new input shape."""

        def __init__(self, compiled):
            self.compiled, self.seen = compiled, set()

        def __call__(self, *args, **kwargs):
            leaves = jax.tree.leaves((args, kwargs))
            if phase[0] and not any(isinstance(x, jax.core.Tracer) for x in leaves):
                key = (phase[0], *((np.shape(x), str(getattr(x, "dtype", type(x)))) for x in leaves))
                if key not in self.seen:
                    self.seen.add(key)
                    text = self.compiled.lower(*args, **kwargs).as_text()
                    shapes = [
                        [int(d) for d in s.split("x") if d]
                        for s in re.findall(r"tensor<((?:\d+x)+)", text)
                    ]
                    shapes += [list(np.shape(x)) for x in leaves]
                    rows = sum(  # (..., 3) int32 index arrays, with any mapped batch axes
                        math.prod(np.shape(x)[:-1])
                        for x in leaves
                        if np.ndim(x) > 1 and np.shape(x)[-1] == 3 and x.dtype == np.int32
                    )
                    longest = max((d for s in shapes for d in s), default=1)
                    records.append((phase[0], longest, rows))
            return self.compiled(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.compiled, name)

    def jit(fun=None, **kwargs):
        if fun is None:
            return lambda f: jit(f, **kwargs)
        return Recorded(real_jit(fun, **kwargs))

    real_fit = HierarchicalOptimizer.fit
    real_strategy = wrapper_module.fit_with_stratified_hybrid_streaming

    def fit(self, *args, **kwargs):
        phase[0] = "solve"
        result = real_fit(self, *args, **kwargs)
        phase[0] = "covariance"
        return result

    def strategy(**kwargs):
        assert kwargs["hybrid_config"]["chunk_size"] == chunk
        out = real_strategy(**kwargs)
        phase[0] = None  # the result step's full forward pass is allowed
        info.update(out[2])
        return out

    standard = StrategyDecision(
        strategy=NLSQStrategy.STANDARD,
        threshold_gb=1000.0,
        index_memory_gb=0.001,
        peak_memory_gb=0.001,
        reason="forced",
    )
    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: standard)
    monkeypatch.setattr(jax, "jit", jit)
    monkeypatch.setattr(HierarchicalOptimizer, "fit", fit)
    monkeypatch.setattr(wrapper_module, "fit_with_stratified_hybrid_streaming", strategy)
    config = axes._streaming_config(
        anti_degeneracy={
            "per_angle_mode": "individual",
            "hierarchical": _HIERARCHICAL,
            "regularization": {"enable": False},
            "shear_weighting": {"enable": False},
        },
        hybrid_streaming={"enable": True, "enable_checkpoints": False, "chunk_size": chunk},
    )

    result = fit_nlsq_jax(_mostly_diagonal_rows(), config, use_adapter=False)

    assert result.recovery_actions == ["hybrid_streaming_optimizer_method"]
    assert info["anti_degeneracy"]["hierarchical_enabled"]
    assert {name for name, _, _ in records} == {"solve", "covariance"}
    assert max(longest for _, longest, _ in records) <= chunk  # no axis of more rows
    assert {name for name, _, rows in records if rows} == {"solve", "covariance"}  # both counted
    assert max(rows for _, _, rows in records) <= chunk  # nor several chunks, however packed


@pytest.mark.parametrize("mode", ["relative", "absolute"])
def test_wired_layer2_equals_the_full_data_formula(monkeypatch, mode):
    """Spec test 1 on the real model: layers 3 and 5 on, uneven sigma, a moved weight table."""
    anti_degeneracy = {
        "per_angle_mode": "individual",
        "hierarchical": _HIERARCHICAL,
        "regularization": {"enable": True, "mode": mode},
        "shear_weighting": {"enable": True},
    }
    monkeypatch.setattr(observed, "_N_PHI", 5)  # layers 3 and 5 need more than three angles
    monkeypatch.setitem(
        observed._ROUTES, "full", (anti_degeneracy, True, "hybrid_streaming_optimizer_method")
    )
    sigma = observed._masked_sigma()
    sigma *= np.random.default_rng(1).uniform(0.8, 1.2, sigma.shape)
    seen, tables = {}, []
    real_jit = jax.jit
    real_setup = hs.configure_streaming_layers
    real_strategy = wrapper_module.fit_with_stratified_hybrid_streaming
    real_covariance = hs.hessian_covariance
    real_fit = HierarchicalOptimizer.fit

    def jit(fun=None, **kwargs):
        if fun is None:
            return lambda f: jit(f, **kwargs)
        compiled = real_jit(fun, **kwargs)
        if getattr(fun, "__name__", "") == "model_fn_pointwise":
            seen["model"] = compiled
        return compiled

    def setup(*args, **kwargs):
        seen["layers"] = real_setup(*args, **kwargs)
        return seen["layers"]

    def strategy(**kwargs):
        kwargs["hybrid_config"] = {**(kwargs.get("hybrid_config") or {}), "chunk_size": 64}
        seen["data"] = kwargs["stratified_data"]
        return real_strategy(**kwargs)

    def reference():
        """Today's loss on all rows, from the strategy's own input and the current weights."""
        data, layers = seen["data"], seen["layers"]
        phi, t1, t2 = (np.asarray(v) for v in (data.phi_flat, data.t1_flat, data.t2_flat))
        times = np.unique(t1)
        i = np.searchsorted(np.unique(phi), phi)
        j, k = np.searchsorted(times, t1), np.searchsorted(times, t2)
        keep = j != k
        x = np.column_stack([i, j, k]).astype(np.int32)[keep]
        y = np.asarray(data.g2_flat)[keep]
        sig = np.asarray(data.sigma)[i, j, k][keep]
        weights = layers.shear_weighter.get_weights_jax()

        def full(p):
            r = hs._sigma_weighted_residuals(y - seen["model"](x, *p), sig)
            total = layers.shear_weighter.apply_weights_to_loss(r, x[:, 0], weights=weights)
            penalty = layers.adaptive_regularizer.compute_regularization_jax(
                p, total / len(y), len(y)
            )
            return total + penalty

        return full, np.asarray(weights)

    def close(got, want):
        atol = 1e-12 * float(np.max(np.abs(want)))
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=atol)

    def fit(self, loss_fn, grad_fn, p0, bounds, **kwargs):
        start = np.asarray(p0, dtype=float)
        uneven = start * np.linspace(0.97, 1.07, start.size)  # unequal per-angle values

        def compare(point):
            full, weights = reference()
            np.testing.assert_allclose(float(loss_fn(point)), full(jnp.asarray(point)), rtol=1e-10)
            close(grad_fn(point), jax.grad(full)(jnp.asarray(point)))
            tables.append(weights)

        compare(start)
        compare(uneven)
        moved = start.copy()
        moved[-1] += 20.0  # phi0 is the last parameter
        kwargs["outer_iteration_callback"](moved, 0)
        compare(uneven)
        seen["result"] = real_fit(self, loss_fn, grad_fn, p0, bounds, **kwargs)
        return seen["result"]

    def covariance(hessian, *args, **kwargs):
        full, _ = reference()
        close(hessian, jax.hessian(full)(jnp.asarray(seen["result"].x)))
        seen["hessian"] = True
        return real_covariance(hessian, *args, **kwargs)

    monkeypatch.setattr(jax, "jit", jit)
    monkeypatch.setattr(hs, "configure_streaming_layers", setup)
    monkeypatch.setattr(wrapper_module, "fit_with_stratified_hybrid_streaming", strategy)
    monkeypatch.setattr(HierarchicalOptimizer, "fit", fit)
    monkeypatch.setattr(hs, "hessian_covariance", covariance)
    observed._fit(monkeypatch, "full", sigma, n_tile=1)

    assert not np.allclose(tables[-1], tables[0])  # the callback moved the weights
    assert seen["hessian"]


def test_layer2_objective_equals_the_stratified_sum_of_squares(monkeypatch):
    captured = {}
    real_fit = HierarchicalOptimizer.fit
    real_make = wrapper_stratified_route.create_stratified_residual_function

    def fit(self, loss_fn, grad_fn, p0, bounds, **kwargs):
        result = real_fit(self, loss_fn, grad_fn, p0, bounds, **kwargs)
        start = np.asarray(p0, dtype=float)
        points = (start, np.asarray(result.x), start * 1.07)
        captured["loss"] = [(p, float(loss_fn(p))) for p in points]
        return result

    def make(*args, **kwargs):
        captured["residuals"] = real_make(*args, **kwargs)
        return captured["residuals"]

    monkeypatch.setattr(HierarchicalOptimizer, "fit", fit)
    monkeypatch.setattr(wrapper_stratified_route, "create_stratified_residual_function", make)
    observed._fit(monkeypatch, "layer2", observed._masked_sigma(), n_tile=1)

    for params, loss in captured["loss"]:
        ssr = float(np.sum(np.asarray(captured["residuals"](params)) ** 2))
        np.testing.assert_allclose(loss, ssr, rtol=1e-12)
```

- [ ] **Step 2: Change the approved test** in `test_layer2_not_streamed.py`: module docstring
  `"""The layer 2 streaming branch carries no "not streamed" record (#98)."""`; rename the first test to
  `test_layer2_result_carries_no_not_streamed_record` and assert that `data_streamed`, `not_streamed_reason` and
  `fallback_occurred` are not in `result.device_info` and `"all data at once"` is not in `caplog.text`.

- [ ] **Step 3: Run** `uv run pytest tests/optimization/test_layer2_chunked.py tests/optimization/test_layer2_not_streamed.py -q`
Expected: FAIL in `test_a_public_fit_compiles_nothing_larger_than_a_chunk` (an axis of thousands of rows, limit 64)
and the renamed record test. The full-data-formula and sum-of-squares tests pass already; they guard parity.

- [ ] **Step 4: Wire the layer-2 block to `ChunkedObjective`.** Replace `_loss_core`, `_vag`, `phi_indices_jax` and
  the `jax.hessian` call. Today's loss, split by rows:

```python
def _data_term(params, rows, shear_w):
    x_rows, y_rows, sigma_chunk = rows
    residuals = _sigma_weighted_residuals(
        y_rows - active_model_fn(x_rows, *params), sigma_chunk
    )
    if _shear_enabled:
        return shear_weighter_local.apply_weights_to_loss(
            residuals, x_rows[:, 0], weights=shear_w
        )
    return jnp.sum(residuals**2)
```

  `rows = (x_data, np.asarray(y_data), sigma)`, `chunk_size` is the function's `chunk_size`, and the penalty (only when
  `adaptive_regularizer` is not `None`) is `compute_regularization_jax(p, s / n, n)` with `n = len(y_data)`.
  `loss_fn` and `grad_fn` call `objective.value_and_grad(params, _current_shear_weights())`; the gradient monitor stays
  in `grad_fn`, so it sees the accumulated loss and gradient once per call. The Hessian is
  `objective.hessian(hier_result.x, _current_shear_weights())` inside today's `try`, and the covariance count becomes
  `objective.n_rows`. Delete `import functools` and the comments that name `_vag` or `phi_indices_jax`; keep the
  comments that still describe the code.

- [ ] **Step 5: Remove the record**: `_LAYER2_NOT_STREAMED`, its warning, `info["not_streamed_reason"]` and the block
  in `wrapper_stratified_route.py` that copies it. Drop imports that become unused.
  Check: `grep -rnE "data_streamed|not_streamed_reason|_LAYER2_NOT_STREAMED" xpcsjax` prints nothing.

- [ ] **Step 6: Run** `uv run pytest tests/optimization/test_layer2_chunked.py tests/optimization/test_layer2_not_streamed.py tests/optimization/test_streaming_time_axes.py tests/optimization/test_hybrid_streaming_singular_hessian.py tests/optimization/test_laminar_streaming_route.py tests/optimization/test_laminar_streaming_diag.py tests/optimization/test_observed_row_count.py tests/optimization/test_count_and_sigma_gaps.py -q`
Expected: all PASS.

- [ ] **Step 7: Update the docs.** Replace the layer-2 paragraph of `heterodyne_memory_strategy.rst` with: "The layer 2
  branch computes its loss, gradient and Hessian in chunks of ``chunk_size`` rows and adds them up. The input data and
  the final residual vector stay in memory, and the result is still built by evaluating the model on all rows at once.
  A Hessian that is non-finite, not positive-definite or numerically
  rank-deficient gives NaN uncertainties with ``covariance_is_placeholder``." In `CHANGELOG.md`, delete the unreleased
  entry "A layer 2 (hierarchical) streaming result says it was not streamed" and add under Unreleased/Changed:
  "**Layer 2 (hierarchical) streaming computes its loss, gradient and Hessian in chunks** (#98) of `chunk_size` rows.
  Results equal the previous ones apart from rounding. The input data and the final residual vector stay in memory."

- [ ] **Step 8: Commit** (then graph refresh commit)

```bash
git add xpcsjax/optimization/nlsq/strategies/hybrid_streaming.py \
  xpcsjax/optimization/nlsq/wrapper_stratified_route.py tests/optimization/test_layer2_chunked.py \
  tests/optimization/test_layer2_not_streamed.py docs/source/theory/heterodyne_memory_strategy.rst CHANGELOG.md
git commit -m "fix(nlsq): compute layer 2 derivatives in chunks"
```

- [ ] **Step 9: Verify the whole branch**, with no other test process running:
  lint and types, then the full suite with six workers and the heavy tests serially:

```bash
make lint
uv run mypy xpcsjax
uv run pytest tests -n 6 --tb=short \
  --deselect tests/optimization/test_heterodyne_joint_escapes.py::test_individual_cmaes_escape_returns_scaling_first \
  --deselect tests/gui/test_worker_handle.py::test_handle_synthesizes_died_on_abnormal_exit \
  --deselect tests/optimization/test_fixed_parameters_integration.py::test_fixed_parameter_survives_stratified_ls_fit
make test-heavy-serial
```

  Expected: all pass. Report any failure by name, including one this work did not cause.
