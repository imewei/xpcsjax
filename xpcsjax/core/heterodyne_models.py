"""Model class hierarchy for heterodyne correlation analysis."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from xpcsjax.config.parameter_registry import AnalysisMode, get_registry
from xpcsjax.core.heterodyne_jax_backend import compute_c2_heterodyne

# Canonical 14-parameter heterodyne names, sourced from xpcsjax's
# parameter registry so the ordering tracks Tasks 24/25 renames
# (``v_beta``, ``phi0_het``) instead of the upstream heterodyne names
# (``beta``, ``phi0``) that would collide with the homodyne flow params.
ALL_PARAM_NAMES: tuple[str, ...] = tuple(get_registry().get_param_names(AnalysisMode.TWO_COMPONENT))


class HeterodyneModelBase(ABC):
    """Abstract base class for heterodyne models."""

    @property
    @abstractmethod
    def n_params(self) -> int:
        """Number of model parameters."""
        ...

    @property
    @abstractmethod
    def param_names(self) -> tuple[str, ...]:
        """Parameter names in order."""
        ...

    @abstractmethod
    def compute_correlation(
        self,
        params: jnp.ndarray,
        t: jnp.ndarray,
        q: float,
        dt: float,
        phi_angle: float,
        contrast: float = 1.0,
        offset: float = 1.0,
    ) -> jnp.ndarray:
        """Compute the model two-time correlation matrix.

        Parameters
        ----------
        params : jnp.ndarray
            Parameter array.
        t : jnp.ndarray
            Time array.
        q : float
            Scattering wavevector magnitude.
        dt : float
            Time step.
        phi_angle : float
            Detector phi angle in degrees.
        contrast : float, optional
            Speckle contrast (the kernel-internal ``beta``), default ``1.0``.
        offset : float, optional
            Baseline offset, default ``1.0``.

        Returns
        -------
        jnp.ndarray
            Correlation matrix.
        """
        ...

    @abstractmethod
    def get_default_params(self) -> np.ndarray:
        """Return the default parameter values."""
        ...


@dataclass
class TwoComponentModel(HeterodyneModelBase):
    """Two-component heterodyne correlation model.

    Implements the canonical 14-parameter model, in registry order
    ``[D0_ref, alpha_ref, D_offset_ref, D0_sample, alpha_sample,
    D_offset_sample, v0, v_beta, v_offset, f0, f1, f2, f3, phi0_het]``:

    - Reference transport (3): ``D0_ref``, ``alpha_ref``, ``D_offset_ref``
    - Sample transport (3): ``D0_sample``, ``alpha_sample``, ``D_offset_sample``
    - Velocity (3): ``v0``, ``v_beta``, ``v_offset``
    - Fraction (4): ``f0``, ``f1``, ``f2``, ``f3``
    - Angle (1): ``phi0_het``

    Notes
    -----
    The parameter registry (``xpcsjax.config.parameter_registry``) is the
    authoritative source for names, ordering, and bounds. The config-facing
    names ``v_beta`` / ``phi0_het`` map to the kernel-internal ``beta`` /
    ``phi0``; both name the same quantities.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> model = TwoComponentModel()
    >>> params = model.get_default_params()
    >>> t = jnp.arange(8.0) * 0.1
    >>> c2 = model.compute_correlation(params, t, q=0.01, dt=0.1, phi_angle=45.0)
    >>> c2.shape
    (8, 8)
    """

    _defaults: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Set default parameter values."""
        if not self._defaults:
            registry = get_registry()
            self._defaults = {
                name: registry.get_param_info(name).default for name in ALL_PARAM_NAMES
            }

    @property
    def n_params(self) -> int:
        """Number of parameters (14)."""
        return 14

    @property
    def param_names(self) -> tuple[str, ...]:
        """Parameter names in canonical order."""
        return ALL_PARAM_NAMES

    def compute_correlation(
        self,
        params: jnp.ndarray,
        t: jnp.ndarray,
        q: float,
        dt: float,
        phi_angle: float,
        contrast: float = 1.0,
        offset: float = 1.0,
    ) -> jnp.ndarray:
        """Compute the two-time heterodyne correlation matrix.

        Parameters
        ----------
        params : jnp.ndarray
            Parameter array, shape ``(14,)`` in canonical registry order.
        t : jnp.ndarray
            Time array.
        q : float
            Scattering wavevector magnitude.
        dt : float
            Time step.
        phi_angle : float
            Detector phi angle in degrees.
        contrast : float, optional
            Speckle contrast (the kernel-internal ``beta``), default ``1.0``.
        offset : float, optional
            Baseline offset, default ``1.0``.

        Returns
        -------
        jnp.ndarray
            Correlation matrix ``c2(t1, t2)``, shape ``(N, N)``.
        """
        return compute_c2_heterodyne(params, t, q, dt, phi_angle, contrast, offset)  # type: ignore[no-any-return]

    def get_default_params(self) -> np.ndarray:
        """Return the default parameter values as an array."""
        return np.array([self._defaults[name] for name in ALL_PARAM_NAMES])

    def params_to_dict(self, params: np.ndarray | jnp.ndarray) -> dict[str, float]:
        """Convert a parameter array to a name-keyed dictionary.

        Parameters
        ----------
        params : np.ndarray or jnp.ndarray
            Parameter array, shape ``(14,)``.

        Returns
        -------
        dict of str to float
            Mapping from canonical parameter names to values.
        """
        return {name: float(params[i]) for i, name in enumerate(ALL_PARAM_NAMES)}

    def dict_to_params(self, param_dict: dict[str, float]) -> np.ndarray:
        """Convert a name-keyed parameter dictionary to an array.

        Missing names fall back to the canonical default value.

        Parameters
        ----------
        param_dict : dict of str to float
            Mapping with parameter names as keys.

        Returns
        -------
        np.ndarray
            Parameter array, shape ``(14,)`` in canonical registry order.
        """
        return np.array([param_dict.get(name, self._defaults[name]) for name in ALL_PARAM_NAMES])

    def compute_fraction(
        self,
        params: np.ndarray | jnp.ndarray,
        t: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute the sample fraction only.

        Parameters
        ----------
        params : np.ndarray or jnp.ndarray
            Full parameter array (the fraction parameters ``f0..f3`` are used).
        t : jnp.ndarray
            Time array.

        Returns
        -------
        jnp.ndarray
            Sample fraction array, smoothly bounded to ``[0, 1]`` -- the same
            function the correlation kernel evaluates, so the reported fraction
            is the one the model actually used.
        """
        from xpcsjax.core.heterodyne_physics_kernel import _fraction

        return _fraction(jnp.asarray(t), params[9], params[10], params[11], params[12])
