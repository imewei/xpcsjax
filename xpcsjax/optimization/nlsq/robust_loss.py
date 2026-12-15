"""JAX robust loss ``rho`` and cost for the scipy/nlsq losses (``f_scale`` fixed at 1.0).

``robust_cost(r, loss) = sum(rho(r**2))`` is the same convention as the host
``covariance.robust_scale_residual_jacobian`` cost (nlsq's ``2 * res.cost``).
``rho`` is evaluated from ``|r|`` in two ranges so it neither cancels for tiny
residuals nor overflows ``r**2`` for huge ones, and stays differentiable.
"""

from __future__ import annotations

import jax.numpy as jnp

_LOSSES = ("linear", "soft_l1", "huber", "cauchy", "arctan")


def rho(loss: str, r: jnp.ndarray) -> jnp.ndarray:
    """Per-element ``rho(r**2)`` (``f_scale = 1``); ``r**2`` for ``linear``."""
    if loss not in _LOSSES:
        raise ValueError(f"unknown robust loss {loss!r}")
    r = jnp.asarray(r, dtype=jnp.float64)
    if loss == "linear":
        return r * r
    a = jnp.abs(r)
    small = a <= 1.0
    # Each `where` branch gets a safe input where it is not selected, so no
    # gradient passes through 0/0 or inf*0.
    s = jnp.where(small, a, 0.5)
    b = jnp.where(small, 2.0, a)
    z = s * s
    if loss == "soft_l1":
        lo = 2.0 * (z / (jnp.sqrt(1.0 + z) + 1.0))  # no cancellation near 0
        hi = 2.0 * (jnp.hypot(1.0, b) - 1.0)
    elif loss == "huber":
        lo = z
        hi = 2.0 * b - 1.0
    elif loss == "cauchy":
        lo = jnp.log1p(z)
        hi = 2.0 * jnp.log(jnp.hypot(1.0, b))
    else:  # arctan
        lo = jnp.arctan(z)
        hi = jnp.pi / 2.0 - jnp.arctan((1.0 / b) ** 2)  # bounded; arctan(b**2) overflows
    return jnp.where(small, lo, hi)


def robust_cost(r: jnp.ndarray, loss: str) -> jnp.ndarray:
    """Scalar ``sum(rho(r))``; ``nan`` if any entry of ``r`` is ``nan`` or ``±inf``.

    The input is checked first because ``rho(inf)`` is finite for ``cauchy``
    and ``arctan``. Traceable under ``jit`` and ``grad``.
    """
    r = jnp.asarray(r, dtype=jnp.float64)
    total = jnp.sum(rho(loss, r))
    return jnp.where(jnp.all(jnp.isfinite(r)), total, jnp.nan)
