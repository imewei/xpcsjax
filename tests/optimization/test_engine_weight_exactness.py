"""A37: the engine route only accepts exactly-uniform (and, for robust loss, exactly-unit) weights."""

import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.exceptions import EngineRouteDeclined
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_engine_route import fit_two_component_via_engine


@pytest.fixture(scope="module")
def synth():
    return make_synthetic_two_component(n_phi=3, n_t=12)


def test_one_slightly_different_weight_is_declined_under_linear_loss(synth):
    model, data, phi = synth
    weights = np.ones_like(data)
    weights[0, 4, 7] += 5e-6
    with pytest.raises(EngineRouteDeclined):
        fit_two_component_via_engine(
            model, data, phi, NLSQConfig(loss="linear", max_nfev=3), weights
        )


def test_slightly_nonunit_uniform_weights_are_declined_under_robust_loss(synth):
    model, data, phi = synth
    weights = np.full_like(data, 1.0 + 5e-6)
    with pytest.raises(EngineRouteDeclined):
        fit_two_component_via_engine(
            model, data, phi, NLSQConfig(loss="soft_l1", max_nfev=3), weights
        )


@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_exactly_uniform_weights_stay_on_the_engine_under_linear_loss(synth, scale):
    model, data, phi = synth
    weights = np.full_like(data, scale)
    result = fit_two_component_via_engine(
        model, data, phi, NLSQConfig(loss="linear", max_nfev=3), weights
    )
    assert result is not None
