"""Layer 2 computes its loss, gradient and Hessian in chunks (#98)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.optimization import _hybrid_streaming_fixtures as small
from tests.optimization.test_streaming_time_axes import _LOWER, _PHYSICS, _UPPER, _layer2_fit
from xpcsjax.optimization.nlsq.adaptive_regularization import (
    AdaptiveRegularizationConfig,
    AdaptiveRegularizer,
)
from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer
from xpcsjax.optimization.nlsq.parameter_utils import ResolvedPhysicalParameters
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
