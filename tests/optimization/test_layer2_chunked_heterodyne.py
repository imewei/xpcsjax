"""two_component layer 2 evaluates its loss, gradient and Hessian in chunks (#104)."""

from __future__ import annotations

import logging
import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.optimization.test_heterodyne_hybrid_streaming import _make_synthetic_heterodyne
from xpcsjax.optimization.nlsq.heterodyne_stratified_data import build_heterodyne_stratified_data
from xpcsjax.optimization.nlsq.hierarchical import HierarchicalOptimizer
from xpcsjax.optimization.nlsq.strategies import heterodyne_hybrid_streaming as hs

_HIERARCHICAL = {
    "enable": True,
    "max_outer_iterations": 1,
    "physical_max_iterations": 3,
    "per_angle_max_iterations": 3,
}
_LOGGER = "xpcsjax.optimization.nlsq.strategies.heterodyne_hybrid_streaming"


class _StopError(Exception):
    """Raised from the patched solver to end a fit once its callbacks are captured."""


def _dataset(n_t=8, noise=1e-3):
    model, c2, phi = _make_synthetic_heterodyne(n_phi=4, n_t=n_t)
    c2 = c2 + np.random.default_rng(20261201).normal(0.0, noise, size=c2.shape)
    return model, build_heterodyne_stratified_data(model, c2, phi, weights=None)


def _call(model, strat, chunk_size, *, regularization):
    lo, hi = model.param_manager.get_bounds()
    return hs.fit_with_stratified_hybrid_streaming_heterodyne(
        stratified_data=strat,
        model=model,
        physical_param_names=list(model.param_manager.varying_names),
        initial_params=np.asarray(model.param_manager.get_initial_values(), dtype=np.float64),
        bounds=(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)),
        hybrid_config={
            "warmup_iterations": 5,
            "max_warmup_iterations": 10,
            "gauss_newton_max_iterations": 5,
            "verbose": 0,
            "chunk_size": chunk_size,
        },
        anti_degeneracy_config={
            "per_angle_mode": "individual",
            "hierarchical": _HIERARCHICAL,
            "regularization": regularization,
        },
    )


def _capture(monkeypatch, model, strat, chunk_size, *, regularization):
    """The loss and gradient callbacks layer 2 hands to its solver."""
    seen = {}

    def fit(self, **kwargs):
        seen.update(kwargs)
        raise _StopError

    monkeypatch.setattr(HierarchicalOptimizer, "fit", fit)
    with pytest.raises(_StopError):
        _call(model, strat, chunk_size, regularization=regularization)
    return seen["loss_fn"], seen["grad_fn"], seen["p0"]


def _full_data_oracle(model, strat):
    """The sum of squared residuals over all rows, differentiated in one piece."""
    model_fn, x, y, p0, _ = hs.build_heterodyne_pointwise_model(
        stratified_data=strat,
        model=model,
        physical_param_names=list(model.param_manager.varying_names),
        per_angle_mode="individual",
    )
    y = jnp.asarray(y)

    def loss(p):
        return jnp.sum((y - model_fn(x, *p)) ** 2)

    return loss, np.asarray(p0), len(y)


def test_layer2_loss_and_gradient_equal_the_full_data_ones(monkeypatch):
    model, strat = _dataset()
    loss, p0, n_rows = _full_data_oracle(model, strat)
    loss_fn, grad_fn, start = _capture(
        monkeypatch, model, strat, 32, regularization={"enable": False}
    )
    assert n_rows > 4 * 32  # several chunks and a short last one
    point = start * (1.0 + 0.01 * np.arange(start.size) / start.size)
    value, grad = jax.value_and_grad(loss)(jnp.asarray(point))
    np.testing.assert_allclose(loss_fn(point), value, rtol=1e-10)
    np.testing.assert_allclose(grad_fn(point), grad, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("mode", ["relative", "absolute"])
def test_layer2_penalty_is_applied_once_not_per_chunk(monkeypatch, mode):
    model, strat = _dataset()
    regularization = {"enable": True, "mode": mode}
    one_chunk = _capture(monkeypatch, model, strat, 10**6, regularization=regularization)
    several = _capture(monkeypatch, model, strat, 32, regularization=regularization)
    point = one_chunk[2] * 1.02
    np.testing.assert_allclose(several[0](point), one_chunk[0](point), rtol=1e-10)
    np.testing.assert_allclose(several[1](point), one_chunk[1](point), rtol=1e-9, atol=1e-12)


def test_layer2_hessian_equals_the_full_data_one(monkeypatch):
    model, strat = _dataset()
    loss, _, _ = _full_data_oracle(model, strat)
    objectives = []
    real = hs.ChunkedObjective

    def record(*args, **kwargs):
        objectives.append(real(*args, **kwargs))
        return objectives[-1]

    monkeypatch.setattr(hs, "ChunkedObjective", record)
    _, _, start = _capture(monkeypatch, model, strat, 32, regularization={"enable": False})
    point = start * 1.01
    np.testing.assert_allclose(
        objectives[0].hessian(point),
        np.asarray(jax.hessian(loss)(jnp.asarray(point))),
        rtol=1e-8,
        atol=1e-10,
    )


def test_layer2_compiles_nothing_larger_than_a_chunk(monkeypatch):
    chunk = 32
    phase, records = [None], []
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

    def fit(self, *args, **kwargs):
        phase[0] = "solve"
        result = real_fit(self, *args, **kwargs)
        phase[0] = "covariance"
        return result

    monkeypatch.setattr(jax, "jit", jit)
    monkeypatch.setattr(HierarchicalOptimizer, "fit", fit)
    # the full-data forward passes after the covariance (SSR, frozen baseline) are not layer 2
    real_info = hs.logger.info

    def info(message, *args, **kwargs):
        if str(message).startswith("L2 hierarchical fit complete"):
            phase[0] = None
        return real_info(message, *args, **kwargs)

    monkeypatch.setattr(hs.logger, "info", info)

    model, strat = _dataset()
    _call(model, strat, chunk, regularization={"enable": False})

    assert {name for name, _, _ in records} == {"solve", "covariance"}
    assert max(longest for _, longest, _ in records) <= chunk  # no axis of more rows
    assert {name for name, _, rows in records if rows} == {"solve", "covariance"}  # both counted
    assert max(rows for _, _, rows in records) <= chunk  # nor several chunks, however packed


def _nearly_singular(n):
    """Positive-definite to the eye, but two directions agree to 1e-14."""
    matrix = np.eye(n)
    matrix[-1, -2] = matrix[-2, -1] = 1.0 - 1e-14
    return matrix


def test_layer2_nearly_singular_hessian_gives_unknown_uncertainties(monkeypatch, caplog):
    def hessian(fun):
        return lambda p: jnp.asarray(_nearly_singular(p.shape[0]))

    monkeypatch.setattr(hs.jax, "hessian", hessian)
    model, strat = _dataset()
    with caplog.at_level(logging.ERROR, logger=_LOGGER):
        popt, pcov, info = _call(model, strat, 10**6, regularization={"enable": False})

    assert pcov.shape == (popt.size, popt.size)
    assert np.all(np.isnan(pcov))
    assert info["covariance_is_placeholder"] is True
    assert info["hybrid_streaming_diagnostics"]["covariance_is_placeholder"] is True
    assert any(
        "singular" in r.getMessage().lower() and "NaN placeholder" in r.getMessage()
        for r in caplog.records
        if r.levelname == "ERROR"
    )


def test_layer2_non_finite_hessian_is_reported_as_such(monkeypatch, caplog):
    def hessian(self, params, aux=None):
        return np.full((params.shape[0],) * 2, np.nan)

    monkeypatch.setattr(hs.ChunkedObjective, "hessian", hessian)
    model, strat = _dataset()
    with caplog.at_level(logging.ERROR, logger=_LOGGER):
        popt, pcov, info = _call(model, strat, 32, regularization={"enable": False})

    assert np.all(np.isnan(pcov))
    assert info["covariance_is_placeholder"] is True
    errors = " ".join(r.getMessage().lower() for r in caplog.records if r.levelname == "ERROR")
    assert "non-finite hessian" in errors
    assert "singular" not in errors  # the cause is named, not a rank failure


def _weighted_dataset():
    """Uneven inverse-variance weights, three masked pixels among the fitted rows."""
    model, c2, phi = _make_synthetic_heterodyne(n_phi=4, n_t=8)
    c2 = c2 + np.random.default_rng(20261201).normal(0.0, 1e-3, size=c2.shape)
    weights = np.random.default_rng(7).uniform(0.5, 4.0, size=c2.shape)
    for angle, t1, t2 in [(0, 3, 5), (1, 2, 6), (2, 6, 2)]:
        weights[angle, t1, t2] = 0.0
    return model, build_heterodyne_stratified_data(model, c2, phi, weights=weights)


@pytest.mark.parametrize("mode", ["relative", "absolute"])
def test_layer2_covariance_hessian_has_one_penalty_and_aligned_weights(monkeypatch, mode):
    from xpcsjax.optimization.nlsq.adaptive_regularization import (
        AdaptiveRegularizationConfig,
        AdaptiveRegularizer,
    )

    model, strat = _weighted_dataset()
    recorded = {}
    real = hs.hessian_covariance

    def record(hessian, s2, count):
        recorded["hessian"] = np.array(hessian)
        return real(hessian, s2, count)

    monkeypatch.setattr(hs, "hessian_covariance", record)
    popt, _, _ = _call(model, strat, 32, regularization={"enable": True, "mode": mode})

    model_fn, x, y, _, meta = hs.build_heterodyne_pointwise_model(
        stratified_data=strat,
        model=model,
        physical_param_names=list(model.param_manager.varying_names),
        per_angle_mode="individual",
    )
    sigma = jnp.asarray(meta["sigma"])
    assert len(y) > 4 * 32  # several chunks
    assert np.isinf(np.asarray(sigma)).sum() == 3  # the masked pixels
    assert np.unique(np.asarray(sigma)[np.isfinite(np.asarray(sigma))]).size > 10  # uneven
    n_rows, n_phi = len(y), 4
    regularizer = AdaptiveRegularizer(
        AdaptiveRegularizationConfig(
            enable=True,
            mode=mode,
            lambda_base=1.0,
            target_cv=0.10,
            auto_tune_lambda=True,
            group_indices=[(0, n_phi), (n_phi, 2 * n_phi)],
        ),
        n_phi,
    )
    y = jnp.asarray(y)

    def data_loss(p):
        residual = y - model_fn(x, *p)
        valid = sigma > 1e-10
        return jnp.sum(jnp.where(valid, (residual / jnp.where(valid, sigma, 1.0)) ** 2, 0.0))

    def full_loss(p):  # one penalty, on the accumulated data loss
        total = data_loss(p)
        return total + regularizer.compute_regularization_jax(p, total / n_rows, n_rows)

    point = jnp.asarray(popt)
    expected = np.asarray(jax.hessian(full_loss)(point))
    without_penalty = np.asarray(jax.hessian(data_loss)(point))
    assert not np.allclose(expected, without_penalty, rtol=1e-3)  # the penalty is visible
    np.testing.assert_allclose(recorded["hessian"], expected, rtol=1e-7, atol=1e-9)
