"""Tests for the JAX-free viz bundle (writer-shape + loader)."""

import json

import numpy as np
import pytest

from xpcsjax.gui.viz_bundle import VizBundle, load_viz_bundle


def _write_fitted(result_dir, **arrays):
    fitted_dir = result_dir / "plots" / "simulated_data"
    fitted_dir.mkdir(parents=True, exist_ok=True)
    np.savez(fitted_dir / "c2_fitted_data.npz", **arrays)


def test_load_missing_returns_none(tmp_path):
    assert load_viz_bundle(tmp_path) is None  # no fitted artifact


def test_load_full_bundle_from_fitted_artifact(tmp_path):
    _write_fitted(
        tmp_path,
        c2_exp=np.ones((2, 8, 8)),
        c2_fitted=np.full((2, 8, 8), 0.25),
        residuals=np.full((2, 8, 8), 0.75),
        t1=np.arange(8.0),
        t2=np.arange(8.0),
        phi_angles=np.array([0.0, 45.0]),
    )
    b = load_viz_bundle(tmp_path)
    assert isinstance(b, VizBundle)
    assert b.exp_c2.shape == (2, 8, 8)
    assert b.model_c2 is not None and b.model_c2.shape == (2, 8, 8)
    assert np.allclose(b.residuals, 0.75)  # read directly from the stored key
    assert b.phi_angles.tolist() == [0.0, 45.0]


def test_exp_only_when_no_fitted_surface(tmp_path):
    # artifact present but missing c2_fitted -> exp-only views (model/residuals None)
    _write_fitted(tmp_path, c2_exp=np.ones((2, 8, 8)))
    b = load_viz_bundle(tmp_path)
    assert b is not None and b.exp_c2.shape == (2, 8, 8)
    assert b.model_c2 is None and b.residuals is None


def _write_fitted(tmp_path, **arrays):
    path = tmp_path / "plots" / "simulated_data" / "c2_fitted_data.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, **arrays)
    return path


def test_text_model_is_dropped_but_experimental_panel_is_kept(tmp_path):
    _write_fitted(tmp_path, c2_exp=np.ones((1, 4, 4)), c2_fitted=np.full((1, 4, 4), "invalid"))
    bundle = load_viz_bundle(tmp_path)
    assert bundle is not None and bundle.model_c2 is None and bundle.residuals is None


def test_text_residuals_are_recomputed_from_a_valid_model(tmp_path):
    _write_fitted(
        tmp_path,
        c2_exp=np.ones((1, 4, 4)),
        c2_fitted=np.full((1, 4, 4), 0.5),
        residuals=np.full((1, 4, 4), "bad"),
    )
    bundle = load_viz_bundle(tmp_path)
    assert bundle is not None
    np.testing.assert_allclose(bundle.residuals, 0.5)


def test_non_numeric_experimental_array_is_a_missing_bundle(tmp_path):
    _write_fitted(tmp_path, c2_exp=np.full((1, 4, 4), "bad"))
    assert load_viz_bundle(tmp_path) is None


def test_truncated_archive_is_a_missing_bundle(tmp_path):
    path = _write_fitted(tmp_path, c2_exp=np.ones((1, 4, 4)))
    path.write_bytes(path.read_bytes()[:-12])
    assert load_viz_bundle(tmp_path) is None


def _frame0_arrays(stored: bool):
    rng = np.random.default_rng(2)
    n = 40
    exp = 1.2 + 0.04 * rng.standard_normal((1, n, n))
    fit = np.full((1, n, n), 1.2)
    fit[:, 0, :] = fit[:, :, 0] = 0.5  # model placeholder where the fit has no data
    arrays = {"c2_exp": exp, "c2_fitted": fit, "t1": np.arange(float(n)), "t2": np.arange(float(n))}
    if stored:  # an artifact written before the fit masked frame 0 itself
        arrays["residuals"] = exp - fit
    return arrays


def _write_mode(tmp_path, mode):
    cfg = tmp_path / "plots" / "simulated_data" / "simulation_config_fitted.json"
    cfg.write_text(json.dumps({"physics": {"analysis_mode": mode}}))


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("mode", ["two_component", "laminar_flow", None])
def test_frame0_blanked_only_for_two_component(tmp_path, mode, stored):
    _write_fitted(tmp_path, **_frame0_arrays(stored))
    if mode is not None:  # None: no JSON beside the NPZ
        _write_mode(tmp_path, mode)
    res = load_viz_bundle(tmp_path).residuals
    blanked = mode == "two_component"
    assert np.isnan(res[:, 0, :]).all() == blanked
    assert np.isnan(res[:, :, 0]).all() == blanked
    assert np.isfinite(res[:, 1:, 1:]).all()
    assert (np.nanmax(np.abs(res)) < 0.3) == blanked  # frame-0 residuals are ~ +0.7


def test_unreadable_mode_json_keeps_residuals(tmp_path):
    _write_fitted(tmp_path, **_frame0_arrays(stored=True))
    (tmp_path / "plots" / "simulated_data" / "simulation_config_fitted.json").write_text(
        "{not json"
    )
    assert np.isfinite(load_viz_bundle(tmp_path).residuals).all()


def test_two_component_bundle_histogram_has_no_frame0_spike(tmp_path, qtbot):
    from xpcsjax.gui.views.plots.residuals import ResidualHistogramView

    _write_fitted(tmp_path, **_frame0_arrays(stored=True))
    _write_mode(tmp_path, "two_component")
    view = ResidualHistogramView()
    qtbot.addWidget(view)
    view.show_distribution(load_viz_bundle(tmp_path).residuals[0])
    edges, counts = view.listDataItems()[0].getData()
    assert edges.max() < 0.3 and counts.size > 0
