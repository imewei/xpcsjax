"""A73: a non-positive or non-finite weight is a mask on every in-memory heterodyne path."""

import numpy as np
import pytest

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_core import fit_nlsq_multi_phi
from xpcsjax.optimization.nlsq.heterodyne_data_prep import (
    n_contributing_rows,
    prepare_fit_data,
    sqrt_mask_weights,
)

BAD = [0.0, -1.0, np.nan, np.inf, -np.inf]


@pytest.mark.parametrize("bad", BAD)
def test_masking_helpers_agree_for_every_bad_weight(bad):
    w = np.ones((2, 6, 6))
    w[:, 2, 4] = w[:, 4, 2] = bad
    np.testing.assert_array_equal(sqrt_mask_weights(w)[:, 2, 4], 0.0)
    assert np.all(sqrt_mask_weights(w)[:, 1, 3] == 1.0)
    assert n_contributing_rows(w) == n_contributing_rows(np.where(np.isfinite(w) & (w > 0), w, 0.0))
    assert n_contributing_rows(w) == n_contributing_rows(np.ones((2, 6, 6))) - 4


def test_prepare_fit_data_masks_bad_weights_and_counts_only_observations():
    c2 = np.ones((6, 6))
    w = np.ones((6, 6))
    w[1, 3] = np.nan
    w[2, 4] = -1.0
    _, sqrt_w, n_data = prepare_fit_data(c2, w)
    assert np.all(np.isfinite(sqrt_w)) and np.count_nonzero(sqrt_w == 0.0) == 2
    assert n_data == np.triu(np.ones((6, 6), dtype=bool)).sum() - 2


@pytest.mark.parametrize("mode", ["averaged", "individual"])
def test_negative_and_nonfinite_weights_match_zero_masking(mode):
    model, c2, phi = make_synthetic_two_component(n_phi=3, n_t=8)
    cfg = NLSQConfig(per_angle_mode=mode, max_nfev=2, loss="linear")
    out = {}
    for label, bad in {"zero": 0.0, "negative": -1.0, "nan": np.nan, "inf": np.inf}.items():
        w = np.ones(c2.shape)
        w[:, 2, 4] = w[:, 4, 2] = bad
        m, _, _ = make_synthetic_two_component(n_phi=3, n_t=8)
        out[label] = fit_nlsq_multi_phi(m, c2, phi, cfg, weights=w)
    ref = out["zero"]
    assert np.isfinite(ref.chi_squared)
    for label, res in out.items():
        assert np.isfinite(res.chi_squared), label
        assert res.chi_squared == pytest.approx(ref.chi_squared, rel=1e-9), label
        assert res.convergence_status == ref.convergence_status, label


@pytest.mark.parametrize("bad", BAD)
def test_stratified_data_maps_every_bad_weight_to_the_inf_sigma_mask(bad):
    from xpcsjax.optimization.nlsq.heterodyne_stratified_data import (
        build_heterodyne_stratified_data,
    )

    model, c2, phi = make_synthetic_two_component(n_phi=2, n_t=8)
    w = np.ones(c2.shape)
    w[:, 2, 4] = w[:, 4, 2] = bad
    data = build_heterodyne_stratified_data(model, c2, phi, weights=w)
    sigma = np.asarray(data.sigma)
    assert np.all(np.isposinf(sigma[:, 2, 4])) and np.all(np.isposinf(sigma[:, 4, 2]))
    assert np.all(sigma[:, 1, 3] == 1.0)
