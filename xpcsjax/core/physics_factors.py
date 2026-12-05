"""Pre-computation and caching of physics factors for XPCS calculations.

========================================

Pre-computes and caches physics factors for efficient XPCS calculations.
This module implements the medium-term and long-term architectural improvements
identified in the architectural comparison analysis.

The PhysicsFactors class provides:
1. Eager pre-computation of physics factors at initialization
2. Immutable, validated factor storage
3. JIT-compatible tuple representation for functional cores
4. Type safety and comprehensive validation

Physics Factors:
----------------
1. wavevector_q_squared_half_dt = 0.5 * q² * dt
   - Used in diffusion correlation: exp(-factor * D_integral)

2. sinc_prefactor = (qL/2π) * dt
   - Used in shear correlation: sinc(prefactor * cos(φ) * gamma_integral)

These factors are computed once and reused across all correlation calculations,
improving both performance and safety by eliminating repeated computation and
validation.
"""

from dataclasses import dataclass

import numpy as np

from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class PhysicsFactors:
    """Pre-computed physics factors for XPCS correlation calculations.

    This immutable dataclass stores pre-computed physics factors that depend
    on experimental configuration (q, L, dt) but not on model parameters.
    By pre-computing these once, we:

    1. Improve performance (no repeated computation)
    2. Enhance safety (validate once at creation)
    3. Enable caching (immutable and hashable)
    4. Support JIT compilation (via tuple representation)

    Attributes
    ----------
    wavevector_q : float
        Scattering wave vector magnitude [Å⁻¹]
        Physical range: 10⁻⁴ to 10⁻¹ Å⁻¹ (typical XPCS)
    stator_rotor_gap : float
        Sample-detector distance (characteristic length) [Å]
        Physical range: 10⁵ to 10⁷ Å (1-1000 μm typical)
    dt : float
        Time step between frames [s]
        Physical range: 10⁻³ to 10² s (typical XPCS frame rates)
    wavevector_q_squared_half_dt : float
        Pre-computed factor: 0.5 * q² * dt
        Used in diffusion correlation calculation
    sinc_prefactor : float
        Pre-computed factor: (q * L / 2π) * dt
        Used in shear correlation calculation

    Examples
    --------
    >>> # Basic usage
    >>> factors = PhysicsFactors.from_config(q=0.01, L=2e6, dt=0.1)
    >>> factors.wavevector_q_squared_half_dt
    5e-06

    >>> # JIT-compatible usage
    >>> import jax
    >>> import jax.numpy as jnp
    >>> @jax.jit
    ... def diffusion_decay(tau, factors_tuple):
    ...     q_factor, _sinc_factor = factors_tuple
    ...     return jnp.exp(-q_factor * tau)
    >>> float(diffusion_decay(0.0, factors.to_tuple()))
    1.0
    >>> # Validation
    >>> PhysicsFactors.from_config(q=-0.01, L=2e6, dt=0.1)
    Traceback (most recent call last):
        ...
    ValueError: wavevector_q must be positive, got -0.01
    """

    # Configuration parameters
    wavevector_q: float
    stator_rotor_gap: float | None
    dt: float

    # Pre-computed factors
    wavevector_q_squared_half_dt: float
    sinc_prefactor: float

    def __post_init__(self) -> None:
        """Validate physics factors after initialization."""
        self._validate()

    @classmethod
    def from_config(
        cls,
        q: float,
        L: float | None,
        dt: float,
    ) -> "PhysicsFactors":
        """Create PhysicsFactors from experimental configuration.

        This is the recommended way to create PhysicsFactors instances.
        It computes the derived factors and validates all values.

        Parameters
        ----------
        q : float
            Scattering wave vector magnitude [Å⁻¹]
        L : float or None
            Stator-rotor gap [Å]. ``None`` outside ``laminar_flow`` (no shear
            term): ``sinc_prefactor`` is then ``0.0`` and unused by the kernels.
        dt : float
            Time step between frames [s]

        Returns
        -------
        PhysicsFactors
            Immutable instance with pre-computed factors

        Raises
        ------
        ValueError
            If any parameter is invalid

        Examples
        --------
        >>> factors = PhysicsFactors.from_config(
        ...     q=0.01,           # 0.01 Å⁻¹
        ...     L=2e6,            # 2000 μm = 2 mm
        ...     dt=0.1            # 0.1 s = 100 ms
        ... )
        >>> factors.wavevector_q_squared_half_dt
        5e-06
        >>> round(factors.sinc_prefactor, 9)
        318.309886184
        """
        # Compute derived factors
        dt_value = dt
        try:
            wavevector_q_squared_half_dt = 0.5 * (q**2) * dt_value
            sinc_prefactor = 0.0 if L is None else 0.5 / np.pi * q * L * dt_value
        except OverflowError as exc:  # q**2 on a huge float, or an int too large for float
            raise ValueError(
                "Computed wavevector_q_squared_half_dt or sinc_prefactor overflows. "
                "Check q, L, and dt values.",
            ) from exc

        # __post_init__ runs self._validate().
        instance = cls(
            wavevector_q=q,
            stator_rotor_gap=L,
            dt=dt_value,
            wavevector_q_squared_half_dt=wavevector_q_squared_half_dt,
            sinc_prefactor=sinc_prefactor,
        )

        logger.debug(f"Created PhysicsFactors: q={q:.6e}, L={L}, dt={dt_value:.6e}")
        logger.debug(f"  q^2*dt/2 = {wavevector_q_squared_half_dt:.6e}")
        logger.debug(f"  q*L*dt/(2*pi) = {sinc_prefactor:.6e}")

        return instance

    def _validate(self) -> None:
        """Validate physics factors for physical consistency.

        Checks:
        1. All values are positive
        2. Values are finite (not NaN or inf)
        3. Values are within physically reasonable ranges

        Raises
        ------
        ValueError
            If any validation check fails
        """
        # Check positivity
        if self.wavevector_q <= 0:
            raise ValueError(f"wavevector_q must be positive, got {self.wavevector_q}")
        if self.stator_rotor_gap is not None and self.stator_rotor_gap <= 0:
            raise ValueError(
                f"stator_rotor_gap must be positive, got {self.stator_rotor_gap}",
            )
        if self.dt <= 0:
            raise ValueError(f"dt must be positive, got {self.dt}")

        # Check finiteness
        if not np.isfinite(self.wavevector_q):
            raise ValueError(f"wavevector_q must be finite, got {self.wavevector_q}")
        if self.stator_rotor_gap is not None and not np.isfinite(self.stator_rotor_gap):
            raise ValueError(
                f"stator_rotor_gap must be finite, got {self.stator_rotor_gap}",
            )
        if not np.isfinite(self.dt):
            raise ValueError(f"dt must be finite, got {self.dt}")

        # Check reasonable ranges (warn but don't fail)
        if self.wavevector_q < 1e-4 or self.wavevector_q > 1.0:
            logger.warning(
                f"wavevector_q = {self.wavevector_q:.6e} A^-1 is outside typical "
                f"XPCS range [1e-4, 1] A^-1",
            )

        if self.stator_rotor_gap is not None and (
            self.stator_rotor_gap < 1e5 or self.stator_rotor_gap > 1e8
        ):
            logger.warning(
                f"stator_rotor_gap = {self.stator_rotor_gap:.6e} A is outside typical "
                f"range [1e5, 1e8] A (10 um - 10 mm)",
            )

        if self.dt < 1e-6 or self.dt > 1e3:
            logger.warning(
                f"dt = {self.dt:.6e} s is outside typical XPCS range [1e-6, 1e3] s",
            )

        # Check derived factors
        if not np.isfinite(self.wavevector_q_squared_half_dt):
            raise ValueError(
                "Computed wavevector_q_squared_half_dt is not finite. Check q and dt values.",
            )
        if not np.isfinite(self.sinc_prefactor):
            raise ValueError(
                "Computed sinc_prefactor is not finite. Check q, L, and dt values.",
            )

    def to_tuple(self) -> tuple[float, float]:
        """Convert to tuple for JIT-compatible function calls.

        Returns the two pre-computed factors as a tuple that can be
        unpacked in JIT-compiled functions. This is the recommended
        way to pass factors to functional cores.

        Returns
        -------
        tuple of (float, float)
            (wavevector_q_squared_half_dt, sinc_prefactor)

        Examples
        --------
        >>> factors = PhysicsFactors.from_config(q=0.01, L=2e6, dt=0.1)
        >>> q_factor, sinc_factor = factors.to_tuple()
        >>> import jax
        >>> import jax.numpy as jnp
        >>> @jax.jit
        ... def g1_diffusion(d_integral, q_factor, sinc_factor):
        ...     return jnp.exp(-q_factor * d_integral)
        >>> float(g1_diffusion(0.0, *factors.to_tuple()))
        1.0
        """
        return (self.wavevector_q_squared_half_dt, self.sinc_prefactor)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization or inspection.

        Returns
        -------
        dict
            Dictionary with all factor values

        Examples
        --------
        >>> factors = PhysicsFactors.from_config(q=0.01, L=2e6, dt=0.1)
        >>> values = factors.to_dict()
        >>> sorted(values)
        ['dt', 'sinc_prefactor', 'stator_rotor_gap', 'wavevector_q', 'wavevector_q_squared_half_dt']
        >>> values['wavevector_q_squared_half_dt']
        5e-06
        >>> round(values['sinc_prefactor'], 9)
        318.309886184
        """
        return {
            "wavevector_q": self.wavevector_q,
            "stator_rotor_gap": self.stator_rotor_gap,
            "dt": self.dt,
            "wavevector_q_squared_half_dt": self.wavevector_q_squared_half_dt,
            "sinc_prefactor": self.sinc_prefactor,
        }

    def _gap_text(self) -> str:
        return "n/a" if self.stator_rotor_gap is None else f"{self.stator_rotor_gap:.6e}"

    def __str__(self) -> str:
        """Human-readable string representation."""
        return (
            f"PhysicsFactors(q={self.wavevector_q:.6e} A^-1, "
            f"L={self._gap_text()} A, "
            f"dt={self.dt:.6e} s)"
        )

    def __repr__(self) -> str:
        """Detailed string representation."""
        return (
            f"PhysicsFactors(\n"
            f"  wavevector_q={self.wavevector_q:.6e},\n"
            f"  stator_rotor_gap={self._gap_text()},\n"
            f"  dt={self.dt:.6e},\n"
            f"  wavevector_q_squared_half_dt={self.wavevector_q_squared_half_dt:.6e},\n"
            f"  sinc_prefactor={self.sinc_prefactor:.6e}\n"
            f")"
        )


def create_physics_factors_from_config_dict(
    config: dict, analysis_mode: str | None = None
) -> PhysicsFactors:
    """Create PhysicsFactors from a configuration dictionary.

    Reads ``dt``, ``scattering.wavevector_q`` and (``laminar_flow`` only)
    ``geometry.stator_rotor_gap`` from ``analyzer_parameters`` through
    :func:`~xpcsjax.config.instrument_settings.require_instrument_settings`;
    nothing is defaulted.

    Parameters
    ----------
    config : dict
        Configuration mapping (see ``require_instrument_settings`` for the keys).
    analysis_mode : str, optional
        Overrides ``config["analysis_mode"]``.

    Returns
    -------
    PhysicsFactors
        Pre-computed physics factors (``stator_rotor_gap`` is ``None`` outside
        ``laminar_flow``).

    Raises
    ------
    xpcsjax.config.instrument_settings.InstrumentSettingsError
        If a setting is missing, invalid or in an old key location.
    """
    from xpcsjax.config.instrument_settings import require_instrument_settings

    s = require_instrument_settings(config, analysis_mode)
    return PhysicsFactors.from_config(q=s.q, L=s.gap, dt=s.dt)


__all__ = ["PhysicsFactors", "create_physics_factors_from_config_dict"]
