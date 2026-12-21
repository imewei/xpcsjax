"""Layer 2 computes its loss, gradient and Hessian in chunks (#98)."""

import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.optimization import _hybrid_streaming_fixtures as small
from tests.optimization import test_observed_row_count as observed
from tests.optimization import test_streaming_time_axes as axes
from tests.optimization.test_streaming_time_axes import _LOWER, _PHYSICS, _UPPER, _layer2_fit
from xpcsjax.optimization.nlsq import covariance as covariance_module
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq import wrapper_stratified_route
from xpcsjax.optimization.nlsq.adaptive_regularization import (
    AdaptiveRegularizationConfig,
    AdaptiveRegularizer,
)
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.parameter_utils import ResolvedPhysicalParameters
from xpcsjax.optimization.nlsq.robust_loss import host_cost, robust_cost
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


def test_a_failing_inversion_gives_a_placeholder_not_an_error(monkeypatch):
    def matrix(n):
        m = 4.0 * np.eye(n)
        m[0, 1] = m[1, 0] = 1.0
        return m

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("inversion failed")

    _patch_hessian(monkeypatch, matrix)
    monkeypatch.setattr(covariance_module, "_inverse_normal_matrix", fail)
    _, pcov, info = _layer2_fit(*small._laminar_dataset())  # the fit survives
    assert np.all(np.isnan(pcov))
    assert info["covariance_is_placeholder"] is True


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


def test_first_derivatives_do_not_pay_for_the_penalty_hessian():
    calls = []

    def penalty(p, s):
        calls.append(1)
        return 0.1 * s * jnp.sum(p**2)

    objective = ChunkedObjective(_term, _rows(), chunk_size=16, penalty=penalty)
    params = jnp.array([0.2, 0.35, 0.5, 0.9, 1.05, 1.2, 0.7])
    objective.value_and_grad(params, jnp.array([0.5, 1.0, 1.5]))
    assert len(calls) == 1  # the loss callback differentiates the penalty once, not twice


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_a_chunk_size_below_one_is_refused(chunk_size):
    with pytest.raises(ValueError, match="chunk_size"):
        ChunkedObjective(_term, _rows(), chunk_size=chunk_size)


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
    # as package-built stratified data does
    data["chunk_sizes"] = [100_200] * 9 + [98_400]
    moved = np.flatnonzero(data["t1_flat"] != data["t2_flat"])[5400:]
    data["t2_flat"][moved] = data["t1_flat"][moved]
    return data


def test_a_public_fit_compiles_nothing_larger_than_a_chunk(monkeypatch):
    chunk = 64
    phase, records, info = [None], [], {}
    real_jit = jax.jit

    class Recorded:
        """A compiled function that notes the longest axis and the row count of each new shape."""

        def __init__(self, compiled):
            self.compiled, self.seen = compiled, set()

        def __call__(self, *args, **kwargs):
            leaves = jax.tree.leaves((args, kwargs))
            if phase[0] and not any(isinstance(x, jax.core.Tracer) for x in leaves):
                key = (
                    phase[0],
                    *((np.shape(x), str(getattr(x, "dtype", type(x)))) for x in leaves),
                )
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


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
@pytest.mark.parametrize("mode", ["relative", "absolute"])
def test_wired_layer2_equals_the_full_data_formula(monkeypatch, mode, loss):
    """Spec test 1 on the real model: layers 3 and 5 on, uneven sigma, a moved weight table.

    ``linear``: the weighted sum of squares, its Hessian covariance. A robust loss: the cost
    ``sum(rho(w * r**2))`` and a penalty on that cost; the covariance is then not the Hessian's.
    """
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
            if loss == "linear":
                total = layers.shear_weighter.apply_weights_to_loss(r, x[:, 0], weights=weights)
            else:
                total = robust_cost(r * jnp.sqrt(weights[x[:, 0]]), loss)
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
    observed._fit(monkeypatch, "full", sigma, n_tile=1, loss=loss)

    assert not np.allclose(tables[-1], tables[0])  # the callback moved the weights
    assert seen.get("hessian", False) is (loss == "linear")


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_layer2_objective_equals_the_stratified_cost(monkeypatch, loss):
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
    observed._fit(monkeypatch, "layer2", observed._masked_sigma(), n_tile=1, loss=loss)

    for params, value in captured["loss"]:
        residual = np.asarray(captured["residuals"](params))
        cost = float(np.sum(residual**2)) if loss == "linear" else host_cost(residual, loss)
        np.testing.assert_allclose(value, cost, rtol=1e-12)
