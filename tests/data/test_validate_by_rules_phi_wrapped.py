"""Regression test: validate_by_rules' phi_range rule must accept wrapped
ranges (min >= max, crossing the -180/180 boundary), matching the production
phi-range validator in config.py which already passes allow_wrapped=True.
"""

from xpcsjax.data.validators import validate_by_rules


def test_validate_by_rules_accepts_wrapped_phi_range():
    config = {"data_filtering": {"phi_range": {"min": 170.0, "max": -170.0}}}
    errors = validate_by_rules(config, "data_filtering")
    assert errors == [], f"wrapped phi_range should be valid, got: {errors}"


def test_validate_by_rules_still_rejects_out_of_bounds_phi_range():
    config = {"data_filtering": {"phi_range": {"min": -400.0, "max": 400.0}}}
    errors = validate_by_rules(config, "data_filtering")
    assert any("phi_range" in e for e in errors)


def test_huge_int_is_reported_not_raised():
    """A47: an int beyond float range is a non-finite value, not an OverflowError."""
    from xpcsjax.data.validators import validate_by_rules, validate_positive_value

    big = 10**400
    assert validate_positive_value(big, "dt") == [f"dt ({big}) must be a finite number"]
    for rule_section in ({"min": big, "max": 1}, {"min": 0, "max": big}):
        errors = validate_by_rules({"data_filtering": {"q_range": rule_section}}, "data_filtering")
        assert errors and any("positive" in e or "finite" in e or "less than" in e for e in errors)
    errors = validate_by_rules(
        {"data_filtering": {"phi_range": {"min": big, "max": 10}}}, "data_filtering"
    )
    assert any("finite" in e for e in errors)


def test_wrapped_phi_and_valid_bounds_unchanged():
    from xpcsjax.data.validators import validate_by_rules

    ok = {
        "data_filtering": {
            "phi_range": {"min": 170, "max": -170},
            "q_range": {"min": 0.1, "max": 1},
        }
    }
    assert validate_by_rules(ok, "data_filtering") == []


def test_text_and_nonnumeric_bounds_are_reported_not_raised():
    from xpcsjax.data.validators import validate_by_rules

    for rng in ({"min": "north", "max": 90}, {"min": 10, "max": [1]}, {"min": True, "max": 5}):
        for key in ("phi_range", "q_range"):
            errors = validate_by_rules({"data_filtering": {key: rng}}, "data_filtering")
            assert errors, (key, rng)
