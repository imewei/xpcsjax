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
