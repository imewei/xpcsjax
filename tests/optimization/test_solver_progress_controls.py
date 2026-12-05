"""A15: ``optimization.nlsq.progress`` reaches the recovery and fallback solver calls."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import pytest

from tests.optimization.test_fixed_parameters_integration import _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq import wrapper
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax
from xpcsjax.optimization.nlsq.fallback_chain import solver_progress_options


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        (None, (2, True)),
        ({}, (2, True)),
        ({"enable": True, "verbose": 2}, (2, True)),
        ({"enable": False}, (0, False)),
        ({"verbose": 0}, (0, False)),
        ({"verbose": 1}, (1, True)),
        ({"verbose": 5}, (2, True)),  # never raised above the default
        ({"verbose": "junk"}, (2, True)),
        ({"enable": "false"}, (0, False)),  # a quoted YAML boolean is read as a boolean
        ({"enable": "true"}, (2, True)),
        ({"enable": None}, (2, True)),  # null means unset
    ],
)
def test_solver_progress_options(cfg, expected):
    assert solver_progress_options(cfg, 2, True) == expected


def test_unreadable_verbose_is_reported(caplog):
    with caplog.at_level("WARNING"):
        assert solver_progress_options({"verbose": "junk"}, 2, True) == (2, True)
    assert "progress.verbose='junk'" in caplog.text


def test_no_progress_flag_when_strategy_has_none():
    assert solver_progress_options({"enable": True}, 2, False) == (2, False)


def _solver_calls(progress):
    calls = []
    original = wrapper.curve_fit

    def record(*pos, **kwargs):
        calls.append((kwargs.get("verbose"), kwargs.get("show_progress")))
        return original(*pos, **kwargs)

    extra = {"optimization": {"nlsq": {"progress": progress}}} if progress else None
    cfg = ConfigManager(config_override=_config("static_isotropic", extra_top=extra))
    data = _synthetic_data("static_isotropic", n_t=10, n_phi=1)
    out = StringIO()
    with patch.object(wrapper, "curve_fit", record), redirect_stdout(out), redirect_stderr(out):
        fit_nlsq_jax(data, cfg, use_adapter=False)
    return calls


def test_quiet_progress_config_reaches_the_recovery_solver():
    calls = _solver_calls({"enable": False, "verbose": 0})
    assert calls
    assert all(verbose == 0 and not show for verbose, show in calls)


def test_default_recovery_solver_options_are_unchanged():
    calls = _solver_calls(None)
    assert calls
    assert all(verbose == 2 for verbose, _ in calls)
