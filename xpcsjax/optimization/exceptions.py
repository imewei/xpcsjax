"""Custom exceptions for NLSQ optimization.

This module defines a comprehensive exception hierarchy for handling
errors specific to NLSQ optimization.

The exception hierarchy enables fine-grained error handling and recovery
strategies tailored to specific failure modes.

Exception Hierarchy:
    NLSQOptimizationError (base)
    ├── NLSQNoObservationsError
    ├── NLSQTimeAxisError
    └── NLSQPreStratifiedInputError

Examples
--------
Using the base exception for generic handling:

>>> try:
...     result = optimizer.fit(data, model, p0)
... except NLSQOptimizationError as e:
...     logger.error(f"Optimization failed: {e}")
...     # Fallback to simpler strategy
...     result = use_fallback_strategy()

Notes
-----
All exceptions inherit from `NLSQOptimizationError`, enabling catch-all
error handling while also supporting fine-grained recovery strategies.

The exception messages are designed to be actionable, providing specific
guidance on how to address each type of failure.

See Also
--------
NLSQWrapper : Main optimization wrapper using these exceptions
xpcsjax.optimization.strategy : Strategy selection and fallback logic
"""

from __future__ import annotations


class NLSQOptimizationError(Exception):
    """Base exception for all NLSQ optimization errors.

    This is the base class for all NLSQ-related exceptions. Catching this
    exception will catch all optimization failures regardless of their specific
    cause.

    Attributes
    ----------
    message : str
        Detailed error message
    error_context : dict
        Additional context about the error (parameters, data characteristics, etc.)

    Examples
    --------
    >>> try:
    ...     result = optimizer.fit(data, model, p0)
    ... except NLSQOptimizationError as e:
    ...     print(f"Optimization failed: {e}")
    ...     print(f"Context: {e.error_context}")
    """

    def __init__(self, message: str, error_context: dict | None = None):
        """Initialize base optimization error.

        Parameters
        ----------
        message : str
            Detailed error message
        error_context : dict, optional
            Additional context about the error
        """
        super().__init__(message)
        self.error_context = error_context or {}

    def __str__(self) -> str:
        """Return formatted error message with context."""
        base_msg = super().__str__()
        if self.error_context:
            context_str = ", ".join(f"{k}={v}" for k, v in self.error_context.items())
            return f"{base_msg} (context: {context_str})"
        return base_msg


class NLSQNoObservationsError(NLSQOptimizationError):
    """No row is left to fit.

    Not a ``ValueError`` or ``RuntimeError``, so the streaming fallback handler
    does not retry the same empty data on another route.
    """


class NLSQTimeAxisError(NLSQOptimizationError):
    """The ``t1`` and ``t2`` columns hold different times.

    Streaming indexes both columns into one time grid built from ``t1``, so
    rows on a second axis would be moved or dropped. Not a ``ValueError``: the route turns that into
    a stratified least-squares fit, and no handler between the strategy and the
    caller may turn this into a fallback or a failed result.
    """


class NLSQPreStratifiedInputError(NLSQOptimizationError):
    """A route cannot read pre-stratified rows (``phi_flat``, ``t1_flat``, ``t2_flat``, ``g2_flat``).

    The out-of-core route reads ``g2`` as a ``(n_phi, n_t1, n_t2)`` grid in axis order, so
    rows in any other order would be paired with the wrong times and fitted without an
    error. Not a ``ValueError`` or ``RuntimeError``, so no fallback handler turns it into
    another route or a failed result.
    """


class AntiDegeneracyConfigError(ValueError):
    """A rejected ``anti_degeneracy`` setting.

    Best-effort solver handlers must re-raise it: falling back would silently
    run a different fit than the one configured.
    """


class EngineRouteDeclined(NotImplementedError):  # noqa: N818 - a routing signal, not an error
    """The two_component engine route deliberately does not handle this fit.

    Raised before any solve starts (duplicate phi, masking or non-uniform
    weights, non-unit weights under a robust loss, an out-of-scope per-angle
    mode, a fixed or tied physics parameter). The dispatcher treats it as
    routine and uses ``fit_nlsq_multi_phi``; any other ``NotImplementedError``
    is a real failure.
    """
