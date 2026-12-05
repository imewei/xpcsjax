"""Tests for the JAX-free viz bundle (writer-shape + loader)."""

import numpy as np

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
