"""Regressions for the 2026-12-09 CLI audit (second batch)."""

from __future__ import annotations

from pathlib import Path

import pytest

from xpcsjax.cli.plot_families import experimental, postfit


def test_experimental_missing_c2_returns_none_without_indexerror(tmp_path) -> None:
    # np.asarray(None) is a 0-d object array (size 1): it must not slip past the empty check.
    assert experimental._plot_experimental_data({"phi_angles_list": [0.0]}, Path(tmp_path)) is None


def test_postfit_missing_c2_returns_none_without_indexerror(tmp_path) -> None:
    class _CM:
        config: dict = {}

        def get_model(self):
            return object()

    out = postfit._save_fit_comparison_only(
        _CM(), {"phi_angles_list": [0.0, 45.0]}, object(), Path(tmp_path)
    )
    assert out is None


@pytest.mark.parametrize(
    "extra",
    [
        ["--time-length", "-1"],
        ["--time-length", "0"],
        ["--start-frame", "0"],
        ["--start-frame", "-2"],
        ["--frame-step", "3"],
        ["--frame-step", "0"],
    ],
)
def test_config_generator_rejects_unusable_frame_settings(extra) -> None:
    from xpcsjax.cli.config_generator import _build_parser

    with pytest.raises(SystemExit):
        _build_parser().parse_args(extra)


def test_config_generator_accepts_valid_frame_settings() -> None:
    from xpcsjax.cli.config_generator import _build_parser

    ns = _build_parser().parse_args(
        ["--time-length", "100", "--start-frame", "1", "--frame-step", "1"]
    )
    assert (ns.time_length, ns.start_frame, ns.frame_step) == (100, 1, 1)


@pytest.mark.parametrize("het", [True, False])
def test_postfit_passes_exclude_frame0_by_family(tmp_path, monkeypatch, het) -> None:
    import numpy as np

    import xpcsjax.viz as viz
    import xpcsjax.viz.nlsq_plots as nlsq_plots

    seen: dict[str, list[bool]] = {"plot_nlsq_fit": [], "plot_residual_map": []}
    for name in seen:
        monkeypatch.setattr(
            viz, name, lambda *a, _n=name, **kw: seen[_n].append(kw["exclude_frame0"])
        )
    monkeypatch.setattr(nlsq_plots, "_evaluate_c2_per_angle", lambda *a, **k: np.ones((4, 4)))
    monkeypatch.setattr(nlsq_plots, "_is_heterodyne_family", lambda model: het)

    class _CM:
        config: dict = {}

        def get_model(self):
            return object()

    class _Result:
        reduced_chi_squared = 1.0

    data = {"c2_exp": np.ones((2, 4, 4)), "phi_angles_list": [0.0, 45.0]}
    out = postfit._save_fit_comparison_only(_CM(), data, _Result(), Path(tmp_path))
    assert out is not None
    assert seen == {"plot_nlsq_fit": [het, het], "plot_residual_map": [het, het]}
