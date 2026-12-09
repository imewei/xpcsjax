"""Coverage for Layer-3 adaptive regularization (audit finding #15).

These exercise the previously-uncovered ``compute_regularization`` branches:
disabled short-circuit, the NaN-guard (audit fix #12), out-of-range and
too-small group indices, and the auto / absolute mode paths. They are pure,
deterministic unit tests — no optimizer execution.
"""

from __future__ import annotations

import logging
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.optimization.nlsq.adaptive_regularization import (
    AdaptiveRegularizationConfig,
    AdaptiveRegularizer,
)


def _make(
    *,
    group_indices: list[tuple[int, int]] | None = None,
    mode: Literal["absolute", "relative", "auto"] = "relative",
    n_phi: int = 3,
    enable: bool = True,
    n_params: int | None = None,
) -> AdaptiveRegularizer:
    cfg = AdaptiveRegularizationConfig(enable=enable, mode=mode, group_indices=group_indices)
    return AdaptiveRegularizer(cfg, n_phi=n_phi, n_params=n_params)


def test_disabled_returns_zero() -> None:
    reg = _make(enable=False)
    assert reg.compute_regularization(np.ones(8), mse=0.04, n_points=1000) == 0.0


def test_nonfinite_params_return_inf() -> None:
    """H-4: NaN/inf params (a diverged step) must force trust-region rejection.

    The penalty must never be NaN (which would poison the loss ambiguously) and
    must not be 0.0 either (which would silently drop the stabilizing term at the
    moment it is most needed). Returning +inf makes the augmented loss
    unambiguously bad so the step is rejected.
    """
    reg = _make(group_indices=[(0, 3), (3, 6)])
    params = np.array([1.0, np.nan, 2.0, 0.5, 0.6, np.inf])
    out = reg.compute_regularization(params, mse=0.04, n_points=1000)
    assert out == np.inf
    assert not np.isnan(out)


def test_out_of_range_group_is_skipped_not_crash() -> None:
    reg = _make(group_indices=[(0, 3), (3, 100)])  # second group runs past params
    params = np.array([0.3, 0.4, 0.5, 1.0, 1.1, 1.2])
    out = reg.compute_regularization(params, mse=0.04, n_points=1000)
    assert np.isfinite(out) and out >= 0.0


def test_singleton_group_is_skipped() -> None:
    reg = _make(group_indices=[(0, 1)])  # n_group < 2 -> no variance to regularize
    params = np.array([0.3, 0.4])
    out = reg.compute_regularization(params, mse=0.04, n_points=1000)
    assert np.isfinite(out) and out >= 0.0


def test_auto_and_absolute_modes_both_finite() -> None:
    params = np.array([0.2, 0.5, 0.8, 1.0, 1.1, 1.2])
    out_auto = _make(group_indices=[(0, 3), (3, 6)], mode="auto", n_phi=6).compute_regularization(
        params, mse=0.04, n_points=1000
    )
    out_abs = _make(
        group_indices=[(0, 3), (3, 6)], mode="absolute", n_phi=6
    ).compute_regularization(params, mse=0.04, n_points=1000)
    assert np.isfinite(out_auto) and out_auto >= 0.0
    assert np.isfinite(out_abs) and out_abs >= 0.0


def test_jax_path_finite_gradient_at_zero_mean_group() -> None:
    """compute_regularization_jax's CV safe-divide must not poison jax.grad.

    A group whose mean is exactly 0 (e.g. a symmetric offset/velocity term
    straddling zero) is the degenerate case the CV penalty exists to catch.
    Regression guard for the both-branches-evaluated-under-JIT gradient
    contamination bug (0/0 -> Inf -> nan in the untaken jnp.where branch).
    """
    reg = _make(group_indices=[(0, 3)], mode="relative", n_phi=6)
    params = jnp.array([-1.0, 0.0, 1.0])

    def loss(p: jnp.ndarray) -> jnp.ndarray:
        return reg.compute_regularization_jax(p, mse=jnp.array(0.04), n_points=1000)

    value = loss(params)
    grad = jax.grad(loss)(params)
    assert jnp.isfinite(value)
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_jax_path_matches_numpy_fallback_at_zero_mean_group() -> None:
    """At mean~=0, compute_regularization_jax's CV must fall back to std (not 0),
    matching compute_regularization's documented "Fallback to absolute std"
    contract for the same input. Regression guard for a fix that sanitized the
    CV numerator (not just the denominator) and silently zeroed the penalty at
    the exact degenerate case it exists to catch.
    """
    group_indices = [(0, 3)]
    params_np = np.array([-1.0, 0.0, 1.0])
    numpy_reg = _make(group_indices=group_indices, mode="relative", n_phi=6)
    numpy_out = numpy_reg.compute_regularization(params_np, mse=0.04, n_points=1000)

    jax_reg = _make(group_indices=group_indices, mode="relative", n_phi=6)
    jax_out = jax_reg.compute_regularization_jax(
        jnp.array(params_np), mse=jnp.array(0.04), n_points=1000
    )
    assert float(jax_out) > 0.0
    assert np.isclose(float(jax_out), numpy_out, rtol=1e-10)


def test_relative_mode_gradient_is_finite_for_a_uniform_group():
    """A uniform per-angle group (std == 0) must not NaN the gradient.

    Every per-angle group is uniform at the quantile-seeded x0, and forming
    CV² via ``jnp.std`` (d std/dx = (x-mean)/(n*std) = 0/0 there) made the
    whole group's gradient block NaN from the first L-BFGS step, so those
    parameters never moved on the streaming L2 path. CV² is now var/mean².
    """
    reg = _make(group_indices=[(0, 5), (5, 10)], mode="relative", n_phi=5, n_params=10)
    uniform = jnp.concatenate([jnp.full(5, 0.3), jnp.full(5, 0.8)])

    def f(p):
        return reg.compute_regularization_jax(p, mse=jnp.array(0.04), n_points=1000)

    g = np.asarray(jax.grad(f)(uniform))
    assert np.all(np.isfinite(g)), g
    assert float(f(uniform)) == pytest.approx(0.0, abs=1e-20)  # zero spread -> zero penalty
    # Non-uniform group: penalty and gradient agree with the var/mean² form.
    spread = uniform.at[5].set(1.0)
    val = float(f(spread))
    grp = np.asarray(spread[5:10])
    expected = float(reg.lambda_value) * (grp.var() / grp.mean() ** 2) * 0.04 * 1000
    assert val == pytest.approx(expected, rel=1e-12)
    assert np.all(np.isfinite(np.asarray(jax.grad(f)(spread))))


def test_jax_singleton_group_does_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    """Size-1 groups are routine in averaged mode: no WARNING from the JAX path."""
    reg = _make(group_indices=[(0, 1), (1, 2)])
    with caplog.at_level(logging.DEBUG):
        reg.compute_regularization_jax(jnp.array([0.3, 0.4]), mse=jnp.array(0.04), n_points=1000)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
