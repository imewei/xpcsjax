"""A65: heterodyne NLSQConfig validator agrees with the dispatcher; bad lambda never reaches a solve."""

import numpy as np
import pytest

from tests.optimization.test_heterodyne_hybrid_streaming import _make_synthetic_heterodyne
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_multi_phi


@pytest.mark.parametrize("mode", ["individual", "auto", "constant", "averaged"])
def test_every_dispatcher_mode_token_validates(mode):
    assert NLSQConfig(per_angle_mode=mode).validate() == []


def test_unknown_mode_is_still_rejected():
    assert any("per_angle_mode" in e for e in NLSQConfig(per_angle_mode="bogus").validate())


@pytest.mark.parametrize("lam", [-1.0, float("nan"), float("inf"), 10**400, -(10**400)])
def test_invalid_regularization_strength_is_a_field_error(lam):
    errors = NLSQConfig(regularization_mode="adaptive", group_variance_lambda=lam).validate()
    assert any("group_variance_lambda" in e for e in errors)


@pytest.mark.parametrize("lam", [-1.0, float("nan")])
def test_strength_is_not_validated_while_layer_three_is_off(lam):
    """The dispatcher skips the check for mode "none", so a config it accepts must validate."""
    assert NLSQConfig(regularization_mode="none", group_variance_lambda=lam).validate() == []


def test_zero_strength_is_valid():
    assert NLSQConfig(regularization_mode="adaptive", group_variance_lambda=0.0).validate() == []


def _problem():
    model, c2, phi = _make_synthetic_heterodyne(n_phi=3, n_t=6)
    return model, c2, phi


def test_negative_lambda_is_rejected_before_any_solve():
    model, c2, phi = _problem()
    config = NLSQConfig(
        per_angle_mode="averaged", regularization_mode="adaptive", group_variance_lambda=-1.0
    )
    with pytest.raises(ValueError, match="group_variance_lambda"):
        fit_nlsq_multi_phi(model, c2, phi, config)


def test_averaged_route_with_zero_lambda_has_finite_zero_penalty_rows():
    model, c2, phi = _problem()
    config = NLSQConfig(
        per_angle_mode="averaged",
        regularization_mode="adaptive",
        group_variance_lambda=0.0,
        max_nfev=5,
    )
    result = fit_nlsq_multi_phi(model, c2, phi, config)
    assert np.all(np.isfinite(result.parameters))
    assert np.isfinite(result.chi_squared)


def test_oversized_integer_strength_is_rejected_before_any_solve():
    model, c2, phi = _problem()
    config = NLSQConfig(regularization_mode="adaptive", group_variance_lambda=10**400)
    with pytest.raises(ValueError, match="group_variance_lambda"):
        fit_nlsq_multi_phi(model, c2, phi, config)
