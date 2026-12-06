"""A15: NLSQConfig(verbose=0) must silence the heterodyne multistart progress bar."""

from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from tests.optimization._heterodyne_fixtures import make_synthetic_two_component
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_multistart import (
    build_multistart_config,
    fit_nlsq_multistart_heterodyne,
)


def _bar_shown(verbose):
    model, data, phi = make_synthetic_two_component(n_phi=3, n_t=12)
    multi = build_multistart_config({"n_starts": 2, "use_screening": False})

    def fit(model, *_):
        return SimpleNamespace(
            parameters=model.param_manager.get_initial_values(),
            chi_squared=1.0,
            success=True,
            nlsq_diagnostics={},
        )

    captured = StringIO()
    with patch("xpcsjax.optimization.nlsq.heterodyne_multistart.fit_nlsq_multi_phi", fit):
        with redirect_stderr(captured):
            fit_nlsq_multistart_heterodyne(
                model, data, phi, NLSQConfig(verbose=verbose), None, multi
            )
    return "Multi-start NLSQ:" in captured.getvalue()


def test_quiet_hides_the_bar():
    assert not _bar_shown(0)


def test_default_verbosity_keeps_the_bar():
    assert _bar_shown(1)
