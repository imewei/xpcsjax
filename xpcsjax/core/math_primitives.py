"""Canonical numerically-safe math primitives shared across physics backends.

This module is the **single source of truth** for math primitives whose
behavior must be identical in the homodyne and heterodyne paths. Historically
``safe_exp`` was defined independently in ``physics_utils.py`` (clip 700) and
``heterodyne_physics_utils.py`` (clip 500); the two silently disagreed for
exponents in (500, 709.78), corrupting heterodyne output at high-q / long-lag
without raising. Consolidating here removes that class of divergence: fix once,
both paths inherit it.

Intentionally **NOT** consolidated here (they differ for sound reasons — do not
naively merge):

- ``trapezoid_cumsum``: homodyne factors ``dt`` out into the wavevector
  prefactor and returns an unscaled cumsum; heterodyne folds ``dt`` into the
  returned values. Different contracts, different signatures.
- the integral matrices: ``physics_utils.create_time_integral_matrix`` takes a
  rate array and returns a smooth-abs'd, zero-diagonal matrix; the heterodyne
  ``create_signed_integral_matrix`` takes a cumsum and returns a raw signed
  difference. Different inputs and different outputs — kept as distinct names.
"""

from __future__ import annotations

import math
from functools import partial

import jax.numpy as jnp
import numpy as np
from jax import jit


@partial(jit, static_argnames=("limit",))
def safe_exp(x: jnp.ndarray | np.ndarray, limit: float = 700.0) -> jnp.ndarray:
    """Overflow-protected exponential, canonical for all physics paths.

    Clips the argument to ``[-limit, limit]`` before ``exp`` to avoid Inf.
    The default ``limit=700`` is the correct float64 bound: ``exp(700) ≈
    1.01e304`` is finite while ``exp(709.79)`` overflows. A smaller clip (the
    old heterodyne value of 500) silently truncates valid exponents in
    ``(500, 709.78)``.

    NaN contract: NaN inputs propagate unchanged (never clipped or laundered).
    Inf inputs are clipped to ±limit and produce exp(±limit) (finite).

    Parameters
    ----------
    x : jnp.ndarray or np.ndarray
        Input array (NumPy or JAX).
    limit : float, default=700.0
        Clipping threshold, ``[-limit, limit]``; keep at 700 for float64. For narrower
        dtypes only the effective upper bound is lowered to the largest value below
        ``log(finfo.max)`` of the result dtype (about 88.7 for float32, 11.09 for float16),
        so the result is finite; the lower bound stays ``-limit``.
        Values > 700 are rejected (assertion) to prevent silent physics truncation.

    Returns
    -------
    jnp.ndarray
        ``exp(clip(x, -limit, limit))`` for finite ``x``; NaN for NaN ``x``;
        ``exp(limit)`` for Inf ``x``.
    """
    assert limit <= 700.0, (
        f"safe_exp limit={limit} exceeds float64 overflow bound (700). "
        "Use limit=700 for float64; smaller limits silently truncate valid physics."
    )
    x = jnp.asarray(x)
    # exp overflows at log(finfo.max): ~88.7 in float32, ~709.8 in float64. Only the UPPER clamp
    # narrows, to the dtype value just below that bound, so valid exponents (e.g. float32 88.5)
    # are kept; the lower clamp stays -limit (exp underflows to 0 or a denormal, never inf).
    # float64 keeps [-limit, limit] because limit <= 700 < 709.78.
    # The result dtype is that of exp of the CLIPPED value: integer input is promoted by the weak
    # float bounds (float64 under x64), while jnp.exp(int) alone would give float32.
    out_dtype = jnp.exp(jnp.zeros((), jnp.clip(x, -limit, limit).dtype)).dtype
    true_log_max = math.log(float(jnp.finfo(out_dtype).max))
    bound = np.array(true_log_max, dtype=out_dtype)
    if float(bound) >= true_log_max:  # rounded up to/over the bound (else it is already below it)
        bound = np.nextafter(bound, np.array(0, dtype=out_dtype))
    upper = min(limit, float(bound))
    x_clipped = jnp.clip(x, -limit, upper)
    return jnp.where(jnp.isnan(x), x, jnp.exp(x_clipped))
