"""Regression tests: CLI abbreviation/numeric validation, EOF abort, viz and logging scoping."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from xpcsjax.cli.args_parser import create_parser


def _parse(*extra: str):
    return create_parser().parse_args(["--config", "c.yaml", *extra])


@pytest.mark.parametrize("flag", ["--threa=4", "--no-ji", "--max-iter=5", "--toler=1e-6"])
def test_abbreviations_rejected(flag):
    # The XLA bootstrap only sees exact tokens, so abbreviations must not parse.
    with pytest.raises(SystemExit):
        _parse(flag)


@pytest.mark.parametrize(
    "extra",
    [
        ["--max-iterations", "0"],
        ["--max-iterations", "-3"],
        ["--tolerance", "0"],
        ["--tolerance", "-1e-6"],
        ["--tolerance", "nan"],
        ["--tolerance", "inf"],
        ["--initial-D0", "nan"],
        ["--initial-alpha", "inf"],
        ["--contrast", "nan"],
        ["--offset-sim=-inf"],
        ["--multistart-n", "0"],
    ],
)
def test_nonpositive_or_nonfinite_numeric_rejected(extra):
    with pytest.raises(SystemExit):
        _parse(*extra)


def test_valid_numeric_overrides_still_parse():
    ns = _parse("--max-iterations", "50", "--tolerance", "1e-8", "--initial-alpha", "-0.5")
    assert (ns.max_iterations, ns.tolerance, ns.initial_alpha) == (50, 1e-8, -0.5)


def test_interactive_eof_aborts_cleanly(monkeypatch, tmp_path, capsys):
    from xpcsjax.cli import config_generator

    def _eof(_mode):
        raise EOFError

    monkeypatch.setattr(config_generator, "interactive_builder", _eof)
    monkeypatch.setattr(
        "sys.argv", ["xpcsjax-config", "--interactive", "--output", str(tmp_path / "o.yaml")]
    )
    with pytest.raises(SystemExit) as exc:
        config_generator.main()
    assert exc.value.code == 1
    assert "Aborted" in capsys.readouterr().out


def test_constant_mode_missing_frozen_scaling_is_actionable():
    from xpcsjax.viz.nlsq_plots import _frozen_constant_scaling

    with pytest.raises(NotImplementedError, match="offset_per_angle_fixed"):
        _frozen_constant_scaling({"contrast_per_angle_fixed": [1.0]})
    c, o = _frozen_constant_scaling(
        {"contrast_per_angle_fixed": [0.3], "offset_per_angle_fixed": [1.0]}
    )
    assert np.allclose(c, [0.3]) and np.allclose(o, [1.0])


def test_reused_decorator_logs_under_each_functions_module(caplog):
    from xpcsjax.utils.logging import log_calls, log_performance

    def f():
        return 1

    def g():
        return 2

    f.__module__ = "mod_f_f41"
    g.__module__ = "mod_g_f41"
    for factory in (
        log_calls(level=logging.INFO),
        log_performance(level=logging.INFO, threshold=0),
    ):
        wf, wg = factory(f), factory(g)
        with caplog.at_level(logging.INFO):
            caplog.clear()
            wg()
        names = {r.name for r in caplog.records}
        assert names and all("mod_g_f41" in n for n in names), names
        assert wf() == 1
