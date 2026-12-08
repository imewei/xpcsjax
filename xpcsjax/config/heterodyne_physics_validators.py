"""Physics constraint validators for heterodyne (``two_component``) parameters.

Registry-driven sanity checks for the 14-parameter heterodyne model. These
rules flag physically suspect or impossible parameter values (and a few
cross-parameter relationships) that the hard bounds in
:mod:`xpcsjax.config.parameter_registry` do not by themselves catch. Diffusion
coefficients are interpreted in Ångström units (Å) consistent with the
registry; velocities are reported in Å/s.

This module provides:

- :data:`PHYSICS_CONSTRAINTS` -- declarative per-parameter constraint rules.
- :func:`validate_single_parameter` / :func:`validate_cross_parameter_constraints`
  / :func:`validate_all_parameters` -- the staged check entry points.
- :func:`validate_parameters` -- convenience wrapper returning a
  :class:`ValidationResult` from an array or dict of parameters.

See Also
--------
xpcsjax.config.physics_validators : Sibling validators for the homodyne models.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from xpcsjax.config.heterodyne_parameter_names import ALL_PARAM_NAMES
from xpcsjax.config.physics_validation_base import (
    SEVERITY_PRIORITY,
    ConstraintRule,
    ConstraintSeverity,
)
from xpcsjax.config.physics_validation_base import PhysicsViolation as _BasePhysicsViolation
from xpcsjax.config.physics_validation_base import is_non_finite as _is_non_finite


class PhysicsViolation(_BasePhysicsViolation):
    """A single triggered physics constraint violation.

    Same fields as :class:`~xpcsjax.config.physics_validation_base.PhysicsViolation`
    (canonical ``.param`` name). ``.parameter`` is kept as a read-only alias for
    one release for this module's existing external readers.
    """

    @property
    def parameter(self) -> str:
        """Alias for :attr:`param` (pre-unification field name)."""
        return self.param


@dataclass
class HeterodyneValidationResult:
    """Outcome of a parameter validation, partitioned by severity.

    Truthy when :attr:`is_valid` is ``True`` (no errors), via
    :meth:`__bool__`.

    Attributes
    ----------
    is_valid : bool
        ``True`` when no ``error``-severity violations were found.
    errors : list of str
        Messages for ``error``-severity violations.
    warnings : list of str
        Messages for ``warning``-severity violations.
    info : list of str
        Messages for ``info``-severity violations.
    """

    is_valid: bool
    errors: list[str]
    warnings: list[str]
    info: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        """Return :attr:`is_valid` so the result is truthy when valid."""
        return self.is_valid


# Back-compat alias (pre-unification name, F1): kept for one release so
# external readers of ``ValidationResult`` (a name collision with homodyne's
# distinct-contract ``core.physics.ValidationResult``) keep working. Every
# reference below this point uses the old name too, resolved through this
# alias.
ValidationResult = HeterodyneValidationResult


PHYSICS_CONSTRAINTS: dict[str, list[ConstraintRule]] = {
    "D0_ref": [
        ConstraintRule(lambda v: v < 0, "must be non-negative", ConstraintSeverity.ERROR),
        ConstraintRule(
            lambda v: v < 1e-12 and v >= 0,
            "near zero; may cause degenerate diffusion",
            ConstraintSeverity.WARNING,
        ),
        ConstraintRule(
            lambda v: v > 1e5,
            "unusually large diffusion coefficient",
            ConstraintSeverity.WARNING,
        ),
    ],
    "D0_sample": [
        ConstraintRule(lambda v: v < 0, "must be non-negative", ConstraintSeverity.ERROR),
        ConstraintRule(
            lambda v: v < 1e-12 and v >= 0,
            "near zero; may cause degenerate diffusion",
            ConstraintSeverity.WARNING,
        ),
        ConstraintRule(
            lambda v: v > 1e5,
            "unusually large diffusion coefficient",
            ConstraintSeverity.WARNING,
        ),
    ],
    "alpha_ref": [
        ConstraintRule(
            lambda v: v < -1.5,
            "strongly subdiffusive (alpha < -1.5)",
            ConstraintSeverity.WARNING,
        ),
        ConstraintRule(lambda v: v > 1.0, "superdiffusive regime", ConstraintSeverity.INFO),
        ConstraintRule(
            lambda v: abs(v) > 2,
            "unusual magnitude (|alpha| > 2)",
            ConstraintSeverity.WARNING,
        ),
    ],
    "alpha_sample": [
        ConstraintRule(
            lambda v: v < -1.5,
            "strongly subdiffusive (alpha < -1.5)",
            ConstraintSeverity.WARNING,
        ),
        ConstraintRule(lambda v: v > 1.0, "superdiffusive regime", ConstraintSeverity.INFO),
        ConstraintRule(
            lambda v: abs(v) > 2,
            "unusual magnitude (|alpha| > 2)",
            ConstraintSeverity.WARNING,
        ),
    ],
    "v0": [
        ConstraintRule(lambda v: v < 0, "negative velocity", ConstraintSeverity.WARNING),
        ConstraintRule(lambda v: v > 1e3, "large velocity (> 1e3 Å/s)", ConstraintSeverity.WARNING),
    ],
    "f0": [
        ConstraintRule(lambda v: not (0 <= v <= 1), "must be in [0, 1]", ConstraintSeverity.ERROR),
    ],
    # f3 is a signed baseline offset inside the kernel's clip to [0, 1]; the registry
    # window is [-1, 1].
    "f3": [
        ConstraintRule(
            lambda v: not (-1 <= v <= 1), "must be in [-1, 1]", ConstraintSeverity.ERROR
        ),
    ],
    "f1": [
        ConstraintRule(
            lambda v: abs(v) > 5,
            "large magnitude; fraction may change rapidly",
            ConstraintSeverity.WARNING,
        ),
    ],
    "beta": [
        ConstraintRule(
            lambda v: abs(v) > 2,
            "unusual magnitude (|beta| > 2)",
            ConstraintSeverity.WARNING,
        ),
    ],
}


def validate_single_parameter(
    param: str,
    value: float,
    min_severity: ConstraintSeverity = ConstraintSeverity.INFO,
) -> list[PhysicsViolation]:
    """Validate a single parameter against its physics constraints.

    Parameters
    ----------
    param : str
        Parameter name. Names with no rules in :data:`PHYSICS_CONSTRAINTS`
        produce no violations.
    value : float
        Parameter value to check.
    min_severity : ConstraintSeverity, optional
        Minimum severity to include. ``INFO`` includes all, ``WARNING``
        includes warnings and errors, ``ERROR`` includes only errors.

    Returns
    -------
    list of PhysicsViolation
        Violations triggered for this parameter, possibly empty.
    """
    min_level = SEVERITY_PRIORITY[min_severity]

    violations: list[PhysicsViolation] = []
    rules = PHYSICS_CONSTRAINTS.get(param, [])

    # Non-finite values (NaN / ±inf) are physically impossible. Flag uniformly
    # as an ERROR for every parameter, including the 5 with no PHYSICS_CONSTRAINTS
    # rules (D_offset_ref, D_offset_sample, v_offset, f2, phi0) — the relational
    # rules below accept NaN silently, since NaN compares False to everything.
    if _is_non_finite(value):
        if SEVERITY_PRIORITY[ConstraintSeverity.ERROR] >= min_level:
            try:
                shown = f"{value:.3e}"
            except (OverflowError, TypeError, ValueError):  # e.g. an int beyond float range
                shown = repr(value)
            violations.append(
                PhysicsViolation(
                    param=param,
                    value=value,
                    message=f"{param}={shown}: non-finite value "
                    "(NaN or infinity is physically impossible)",
                    severity=ConstraintSeverity.ERROR,
                )
            )
        return violations

    for rule in rules:
        if SEVERITY_PRIORITY[rule.severity] < min_level:
            continue
        try:
            triggered = rule.condition(value)
        except (TypeError, ValueError):  # non-numeric value: skip the rule (homodyne parity)
            continue
        if triggered:
            violations.append(
                PhysicsViolation(
                    param=param,
                    value=value,
                    message=f"{param}={value:.3e}: {rule.message}",
                    severity=rule.severity,
                )
            )

    return violations


def validate_cross_parameter_constraints(
    params: dict[str, float],
    min_severity: ConstraintSeverity = ConstraintSeverity.INFO,
) -> list[PhysicsViolation]:
    """Validate constraints that span multiple parameters.

    Parameters
    ----------
    params : dict
        Mapping of parameter name to value.
    min_severity : ConstraintSeverity, optional
        Minimum severity to include.

    Returns
    -------
    list of PhysicsViolation
        Cross-parameter violations triggered, possibly empty.

    Notes
    -----
    The cross-parameter checks are:

    - ``f0 + f3 > 1`` (``warning``): the unclipped fraction saturates at 1 (the kernel
      clips it to ``[0, 1]``, so this is not an impossible state).
    - ``|D_offset_ref / D0_ref| > 0.5`` (``warning``): offset dominates diffusion.
    - ``|D_offset_sample / D0_sample| > 0.5`` (``warning``): offset dominates
      diffusion.
    - ``v0 <= 0`` (``info``): the two-component model expects a positive
      velocity.
    """
    min_level = SEVERITY_PRIORITY[min_severity]
    violations: list[PhysicsViolation] = []

    # f0 + f3 > 1
    if "f0" in params and "f3" in params:
        total = params["f0"] + params["f3"]
        if total > 1.0 and SEVERITY_PRIORITY[ConstraintSeverity.WARNING] >= min_level:
            violations.append(
                PhysicsViolation(
                    param="f0+f3",
                    value=total,
                    message=f"f0 + f3 = {total:.3f} > 1; sample fraction saturates at 1 (clipped)",
                    severity=ConstraintSeverity.WARNING,
                )
            )

    # D_offset_ref / D0_ref ratio
    if "D_offset_ref" in params and "D0_ref" in params and params["D0_ref"] > 0:
        ratio = params["D_offset_ref"] / params["D0_ref"]
        if abs(ratio) > 0.5 and SEVERITY_PRIORITY[ConstraintSeverity.WARNING] >= min_level:
            violations.append(
                PhysicsViolation(
                    param="D_offset_ref/D0_ref",
                    value=ratio,
                    message=f"|D_offset_ref/D0_ref| = {abs(ratio):.3f} > 0.5; offset dominates diffusion",
                    severity=ConstraintSeverity.WARNING,
                )
            )

    # D_offset_sample / D0_sample ratio
    if "D_offset_sample" in params and "D0_sample" in params and params["D0_sample"] > 0:
        ratio = params["D_offset_sample"] / params["D0_sample"]
        if abs(ratio) > 0.5 and SEVERITY_PRIORITY[ConstraintSeverity.WARNING] >= min_level:
            violations.append(
                PhysicsViolation(
                    param="D_offset_sample/D0_sample",
                    value=ratio,
                    message=f"|D_offset_sample/D0_sample| = {abs(ratio):.3f} > 0.5; offset dominates diffusion",
                    severity=ConstraintSeverity.WARNING,
                )
            )

    # v0 positive check (informational for two_component context)
    if (
        "v0" in params
        and params["v0"] <= 0
        and SEVERITY_PRIORITY[ConstraintSeverity.INFO] >= min_level
    ):
        violations.append(
            PhysicsViolation(
                param="v0",
                value=params["v0"],
                message=f"v0={params['v0']:.3e} is non-positive; two-component model requires positive velocity",
                severity=ConstraintSeverity.INFO,
            )
        )

    return violations


def validate_all_parameters(
    params: dict[str, float],
    min_severity: ConstraintSeverity = ConstraintSeverity.INFO,
) -> list[PhysicsViolation]:
    """Validate all parameters against single- and cross-parameter constraints.

    Parameters
    ----------
    params : dict
        Mapping of parameter name to value.
    min_severity : ConstraintSeverity, optional
        Minimum severity to include.

    Returns
    -------
    list of PhysicsViolation
        Every triggered violation, sorted by severity (errors first, then
        warnings, then info).

    See Also
    --------
    validate_single_parameter : Per-parameter checks.
    validate_cross_parameter_constraints : Inter-parameter checks.
    """
    violations: list[PhysicsViolation] = []

    # Single-parameter constraints
    for param, value in params.items():
        violations.extend(validate_single_parameter(param, value, min_severity))

    # Cross-parameter constraints
    violations.extend(validate_cross_parameter_constraints(params, min_severity))

    # Sort: errors first, then warnings, then info
    severity_order = {
        ConstraintSeverity.ERROR: 0,
        ConstraintSeverity.WARNING: 1,
        ConstraintSeverity.INFO: 2,
    }
    violations.sort(key=lambda v: severity_order[v.severity])

    return violations


def validate_parameters(params: np.ndarray | dict[str, float]) -> ValidationResult:
    """Validate heterodyne model parameters against physical constraints.

    Convenience wrapper over :func:`validate_all_parameters` that accepts the
    packed parameter array directly and returns a severity-partitioned
    :class:`ValidationResult`.

    Parameters
    ----------
    params : numpy.ndarray or dict
        Either a length-14 array (positionally aligned with
        :data:`~xpcsjax.config.heterodyne_parameter_names.ALL_PARAM_NAMES`) or
        a dict mapping parameter names to values.

    Returns
    -------
    ValidationResult
        Result with ``errors``, ``warnings``, and ``info`` message lists. An
        array whose length is not 14 yields an invalid result with a single
        descriptive error.
    """
    if isinstance(params, np.ndarray):
        if params.ndim != 1 or len(params) != 14:
            return ValidationResult(
                is_valid=False,
                errors=[f"Expected a 1-D array of 14 parameters, got shape {params.shape}"],
                warnings=[],
            )
        param_dict = {name: float(params[i]) for i, name in enumerate(ALL_PARAM_NAMES)}
    else:
        param_dict = dict(params)

    # Use the new severity-stratified system
    violations = validate_all_parameters(param_dict)

    errors = [v.message for v in violations if v.severity == ConstraintSeverity.ERROR]
    warnings = [v.message for v in violations if v.severity == ConstraintSeverity.WARNING]
    info = [v.message for v in violations if v.severity == ConstraintSeverity.INFO]

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        info=info,
    )
