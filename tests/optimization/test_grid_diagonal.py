"""Regression tests for unstratified homodyne observations (#164)."""

import numpy as np

from tests.optimization.test_l4_callback_observational import _build_laminar_fit
from xpcsjax.data.xpcs_loader import _maybe_apply_mandatory_diagonal_correction


def test_raw_grid_matches_loader_and_already_corrected_fit():
    fit, data, cfg = _build_laminar_fit()
    data["t1"] = data["t2"] = data["t1"] * cfg.config["analyzer_parameters"]["dt"]
    original = data["c2_exp"].copy()
    loaded = _maybe_apply_mandatory_diagonal_correction(data.copy())
    baseline = fit({**loaded, "_diagonal_corrected": True}, cfg)
    for sample in (loaded, data):
        result = fit(sample, cfg)
        assert result.chi_squared == baseline.chi_squared
        assert 0 < baseline.chi_squared < np.inf
        np.testing.assert_array_equal(result.parameters, baseline.parameters)
    np.testing.assert_array_equal(data["c2_exp"], original)


def test_grid_marker_and_layout_guards(caplog):
    from types import SimpleNamespace

    from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

    wrapper = NLSQWrapper()
    t = np.array([0.0, 0.1, 0.5])
    raw = np.eye(3)[None]
    data = SimpleNamespace(phi=[0.0], t1=t, t2=t, g2=raw, sigma=raw + 1)
    with caplog.at_level("INFO"):
        _, y = wrapper._prepare_xy_data(data)
        np.testing.assert_array_equal(y, np.zeros(9))
        np.testing.assert_array_equal(wrapper._prepare_sigma_data(data, 9), (raw + 1).ravel())
        data._diagonal_corrected = True
        np.testing.assert_array_equal(wrapper._prepare_xy_data(data)[1], raw.ravel())
        data._diagonal_corrected = False
        for grid in (raw.ravel(), raw[0], raw[:, :, :2], raw[:, :1, :1]):
            data.g2 = grid
            if grid.ndim == 3:
                data.t1, data.t2 = t[: grid.shape[1]], t[: grid.shape[2]]
            np.testing.assert_array_equal(wrapper._prepare_xy_data(data)[1], grid.ravel())
    assert caplog.text.count("Corrected the experimental c2 diagonal") == 1


def test_static_multistart_matches_loader():
    from tests.optimization.test_static_individual_invariant import _static_cfg
    from xpcsjax.core.homodyne_model import HomodyneModel
    from xpcsjax.optimization.nlsq import fit_nlsq

    cfg = _static_cfg("individual", 16)
    cfg.config["optimization"]["nlsq"]["multi_start"] = {
        "enable": True,
        "n_starts": 2,
        "n_workers": 1,
        "use_screening": False,
        "seed": 42,
    }
    t = 0.1 * np.arange(16)
    phi = np.linspace(0.0, 90.0, 4)
    c2 = HomodyneModel(cfg.config).compute_c2(
        np.array([1000.0, 0.5, 10.0]), phi, contrast=0.3, offset=1.0
    )
    raw = np.asarray(c2) + np.random.default_rng(5).normal(0.0, 5e-4, c2.shape)
    data = dict(phi_angles_list=phi, c2_exp=raw, t1=t, t2=t, wavevector_q_list=np.array([0.0237]))
    loaded = _maybe_apply_mandatory_diagonal_correction(data.copy())
    baseline = fit_nlsq(loaded, cfg)
    result = fit_nlsq(data, cfg)
    assert 0 < baseline.chi_squared < np.inf
    assert result.chi_squared == baseline.chi_squared
    np.testing.assert_array_equal(result.parameters, baseline.parameters)
