"""A27: malformed optional axis metadata falls back to frame indices instead of crashing a view."""

import numpy as np
import pytest

from xpcsjax.gui.viz_bundle import load_viz_bundle


def _write(tmp_path, **extra):
    path = tmp_path / "plots/simulated_data/c2_fitted_data.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, c2_exp=np.ones((1, 4, 4)), **extra)
    return tmp_path


@pytest.mark.parametrize("key", ["t1", "t2", "phi_angles"])
def test_nonnumeric_axis_becomes_none(tmp_path, key):
    bundle = load_viz_bundle(_write(tmp_path, **{key: np.array(["bad", "metadata"])}))
    assert (
        bundle is not None and getattr(bundle, "phi_angles" if key == "phi_angles" else key) is None
    )


def test_valid_axes_are_kept(tmp_path):
    bundle = load_viz_bundle(
        _write(tmp_path, t1=np.arange(4.0), t2=np.arange(4), phi_angles=np.array([12.5]))
    )
    assert bundle.t1.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert bundle.t2.tolist() == [0, 1, 2, 3]
    assert bundle.phi_angles.tolist() == [12.5]


def test_malformed_axes_do_not_break_the_grid(tmp_path, qtbot):
    from xpcsjax.gui.views.plots.grid import PhiResultsGrid

    bundle = load_viz_bundle(
        _write(
            tmp_path, t1=np.array(["bad", "metadata"]), t2=np.arange(4), phi_angles=np.array(["x"])
        )
    )
    grid = PhiResultsGrid()
    qtbot.addWidget(grid)
    grid.set_bundle(bundle)
    assert grid.section_count() == 1


def test_malformed_residuals_are_recomputed_from_exp_and_model(tmp_path):
    exp = np.full((2, 4, 4), 1.2)
    model = np.full((2, 4, 4), 1.1)
    path = tmp_path / "plots/simulated_data/c2_fitted_data.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, c2_exp=exp, c2_fitted=model, residuals=np.array([0.1, 0.2]))
    bundle = load_viz_bundle(tmp_path)
    assert bundle.residuals.shape == exp.shape
    np.testing.assert_allclose(bundle.residuals, exp - model)


def test_well_shaped_stored_residuals_are_kept(tmp_path):
    exp, model = np.full((1, 4, 4), 1.2), np.full((1, 4, 4), 1.1)
    stored = np.full((1, 4, 4), 0.5)
    path = tmp_path / "plots/simulated_data/c2_fitted_data.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, c2_exp=exp, c2_fitted=model, residuals=stored)
    np.testing.assert_array_equal(load_viz_bundle(tmp_path).residuals, stored)


@pytest.mark.parametrize("key", ["c2_fitted", "residuals", "t1"])
def test_dropped_nonnumeric_array_is_logged(tmp_path, caplog, key):
    extra = {key: np.array(["bad", "data"])}
    with caplog.at_level("WARNING", logger="xpcsjax.gui.viz_bundle"):
        bundle = load_viz_bundle(_write(tmp_path, **extra))
    assert bundle is not None
    assert f"Ignoring {key!r}" in caplog.text
