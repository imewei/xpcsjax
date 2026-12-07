"""Coverage for the heterodyne physics-constraint validators (audit finding #5).

These validators had ZERO test imports despite being the heterodyne input gate
that reached per-angle-mode parity in Phase 6. Pure, deterministic checks.
"""

from __future__ import annotations

from xpcsjax.config.heterodyne_physics_validators import (
    ConstraintSeverity,
    validate_cross_parameter_constraints,
    validate_single_parameter,
)


def test_single_parameter_flags_negative_diffusion() -> None:
    violations = validate_single_parameter("D0_ref", -5.0)
    assert len(violations) >= 1
    assert any(v.severity is ConstraintSeverity.ERROR for v in violations)


def test_single_parameter_valid_value_no_violations() -> None:
    assert validate_single_parameter("D0_ref", 1.0) == []


def test_single_parameter_min_severity_filters_warnings() -> None:
    near_zero = 5e-13  # non-negative but below 1e-12 -> WARNING-level rule
    assert len(validate_single_parameter("D0_ref", near_zero)) >= 1
    # Raising the floor to ERROR filters the warning out.
    assert (
        validate_single_parameter("D0_ref", near_zero, min_severity=ConstraintSeverity.ERROR) == []
    )


def test_cross_parameter_fraction_sum_exceeds_unity() -> None:
    # The kernel clips the fraction to [0, 1], so f0 + f3 > 1 saturates: a warning, not an error.
    violations = validate_cross_parameter_constraints({"f0": 0.7, "f3": 0.5})
    assert [v.severity for v in violations] == [ConstraintSeverity.WARNING]
    assert (
        validate_cross_parameter_constraints(
            {"f0": 0.7, "f3": 0.5}, min_severity=ConstraintSeverity.ERROR
        )
        == []
    )


def test_f3_negative_registry_value_is_valid_and_out_of_window_is_error() -> None:
    # Registry window for f3 is [-1, 1]; negative baselines are legitimate.
    assert validate_single_parameter("f3", -0.5) == []
    assert any(
        v.severity is ConstraintSeverity.ERROR for v in validate_single_parameter("f3", -1.5)
    )
    assert any(v.severity is ConstraintSeverity.ERROR for v in validate_single_parameter("f3", 1.5))


def test_single_parameter_nonnumeric_and_huge_int_do_not_raise() -> None:
    # Non-numeric: rules are skipped (homodyne parity), no TypeError.
    assert validate_single_parameter("f0", "abc") == []  # type: ignore[arg-type]
    # int beyond float range is classified non-finite; formatting must not OverflowError.
    violations = validate_single_parameter("f0", 10**400)
    assert [v.severity for v in violations] == [ConstraintSeverity.ERROR]


def test_cross_parameter_valid_fractions() -> None:
    assert validate_cross_parameter_constraints({"f0": 0.2, "f3": 0.3}) == []


def test_cross_parameter_offset_ref_dominance_positive() -> None:
    violations = validate_cross_parameter_constraints({"D_offset_ref": 700.0, "D0_ref": 1000.0})
    assert any(v.parameter == "D_offset_ref/D0_ref" for v in violations)


def test_cross_parameter_offset_ref_dominance_negative() -> None:
    # D_offset_ref/D0_ref = -0.6 dominates just as much as +0.6 (audit finding:
    # C045 real fit had ratio -0.503, unflagged by the pre-fix `ratio > 0.5`
    # one-sided check).
    violations = validate_cross_parameter_constraints({"D_offset_ref": -600.0, "D0_ref": 1000.0})
    assert any(v.parameter == "D_offset_ref/D0_ref" for v in violations)


def test_cross_parameter_offset_sample_dominance_negative() -> None:
    violations = validate_cross_parameter_constraints(
        {"D_offset_sample": -600.0, "D0_sample": 1000.0}
    )
    assert any(v.parameter == "D_offset_sample/D0_sample" for v in violations)


def test_cross_parameter_offset_ref_below_threshold_no_violation() -> None:
    violations = validate_cross_parameter_constraints({"D_offset_ref": -100.0, "D0_ref": 1000.0})
    assert violations == []
