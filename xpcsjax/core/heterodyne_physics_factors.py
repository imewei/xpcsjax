"""Pre-computed physics factors for efficient correlation computation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from xpcsjax.config.types import coerce_finite_float

if TYPE_CHECKING:
    pass


@dataclass
class PhysicsFactors:
    """Pre-computed physics factors that do not depend on fit parameters.

    These are computed once from the experimental setup and reused across all
    optimization iterations for efficiency. This is the heterodyne-specific
    ``PhysicsFactors``, distinct from the homodyne
    :class:`xpcsjax.core.physics_factors.PhysicsFactors`.

    Attributes
    ----------
    t : jnp.ndarray
        Time array, shape ``(N,)``.
    q : float
        Scattering wavevector magnitude.
    q_squared : float
        Pre-computed ``q**2``.
    dt : float
        Time step.
    n_times : int
        Number of time points.
    phi_angle : float
        Detector phi angle in degrees.
    """

    # Time arrays
    t: jnp.ndarray  # Time array, shape (N,)

    # Scattering
    q: float  # Wavevector magnitude
    q_squared: float  # q²

    # Temporal
    dt: float  # Time step
    n_times: int  # Number of time points

    # Geometry
    phi_angle: float  # Detector phi angle (degrees)

    def __post_init__(self) -> None:
        """Validate that ``q`` and ``dt`` are finite and strictly positive."""
        if not math.isfinite(self.q) or self.q <= 0:
            raise ValueError(f"q must be finite and positive, got {self.q}")
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError(f"dt must be finite and positive, got {self.dt}")
        if not math.isfinite(self.q_squared):
            raise ValueError(f"q**2 must be finite, got {self.q_squared} for q={self.q}")


def create_physics_factors(
    n_times: int,
    dt: float,
    q: float,
    phi_angle: float = 0.0,
    t_start: float = 0.0,
) -> PhysicsFactors:
    """Create physics factors from experimental parameters.

    Parameters
    ----------
    n_times : int
        Number of time points.
    dt : float
        Time step.
    q : float
        Scattering wavevector magnitude.
    phi_angle : float, optional
        Detector phi angle in degrees, default ``0.0``.
    t_start : float, optional
        Starting time, default ``0.0``.

    Returns
    -------
    PhysicsFactors
        A populated physics-factors instance.
    """
    # Oversized ints would raise OverflowError and 1e200-scale values overflow the derived
    # q**2 / time endpoint to inf: reject all of them before any array is built.
    q_val = coerce_finite_float(q, context="q")
    dt_val = coerce_finite_float(dt, context="dt")
    phi_val = coerce_finite_float(phi_angle, context="phi_angle")
    start_val = coerce_finite_float(t_start, context="t_start")
    if not math.isfinite(q_val * q_val):
        raise ValueError(f"q**2 overflows for q={q_val}")
    if not math.isfinite(start_val + max(n_times - 1, 0) * dt_val):
        raise ValueError(
            f"time axis overflows: t_start={start_val}, dt={dt_val}, n_times={n_times}"
        )
    # Host-side NumPy check in the ACTIVE JAX float dtype (float32 when x64 is off): a
    # Python-finite value can overflow, or underflow a positive value to 0, once rounded.
    # No device round trip; the grid itself is computed below exactly as before.
    ftype = np.dtype(jnp.result_type(float))
    last = max(n_times - 1, 0)
    with np.errstate(all="ignore"):
        q_c, dt_c, st_c = ftype.type(q_val), ftype.type(dt_val), ftype.type(start_val)
        checks = {
            "q": (q_val, q_c),
            "q**2": (q_val * q_val, q_c * q_c),
            "dt": (dt_val, dt_c),
            "t_start": (start_val, st_c),
            "time axis endpoint": (start_val + last * dt_val, st_c + ftype.type(last) * dt_c),
        }
    for name, (exact, rounded) in checks.items():
        if not np.isfinite(rounded):
            raise ValueError(f"{name}={exact} is not representable as {ftype}")
    # dt and q**2 must stay positive: they must also be NORMAL numbers, because JAX CPU flushes
    # denormals to zero (a float32 dt of 1e-40 would produce an all-zero time axis).
    tiny = np.finfo(ftype).tiny
    for name, rounded in (("q**2", checks["q**2"][1]), ("dt", checks["dt"][1])):
        if not rounded >= tiny:
            raise ValueError(f"{name}={checks[name][0]} is below the smallest normal {ftype} value")
    t = jnp.arange(n_times) * dt_val + start_val
    return PhysicsFactors(
        t=t,
        q=q_val,
        q_squared=q_val * q_val,
        dt=dt_val,
        n_times=n_times,
        phi_angle=phi_val,
    )
