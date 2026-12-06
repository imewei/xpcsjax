"""A missing instrument setting is a configuration error: multistart must not turn it into failed starts.

``InstrumentSettingsError`` is a ``ValueError``, and the multistart runners catch ``ValueError``
to keep one bad start from aborting the sweep. A missing ``dt`` is not a bad start: every start
would fail the same way, and the caller got an unsuccessful result instead of the error.
"""

import numpy as np
import pytest

from tests.optimization import test_fit_input_axes as axes
from xpcsjax.config.instrument_settings import InstrumentSettingsError
from xpcsjax.optimization.nlsq import core as core_module
from xpcsjax.optimization.nlsq.core import fit_nlsq_multistart
from xpcsjax.optimization.nlsq.multistart import _run_sequential, _run_start_safely
from xpcsjax.optimization.nlsq.progress import MultiStartProgressTracker

_STARTS = np.zeros((2, 3))


def _settings_error(_idx: int, _start: np.ndarray) -> None:
    raise InstrumentSettingsError(("analyzer_parameters.dt",), (), ())


def _bad_start(_idx: int, _start: np.ndarray) -> None:
    raise ValueError("one bad start")


def test_a_settings_error_survives_a_process_pool_round_trip() -> None:
    """Workers send it through pickle; the parent must see the same fields and message."""
    import pickle

    original = InstrumentSettingsError(("analyzer_parameters.dt",), ("x=-1",), ("old.key",))
    clone = pickle.loads(pickle.dumps(original))
    assert (clone.missing, clone.invalid, clone.structural) == (
        original.missing,
        original.invalid,
        original.structural,
    )
    assert str(clone) == str(original)


def test_the_sequential_runner_propagates_a_settings_error() -> None:
    with pytest.raises(InstrumentSettingsError):
        _run_sequential(_settings_error, _STARTS)


def test_the_sequential_runner_still_survives_a_bad_start() -> None:
    results = _run_sequential(_bad_start, _STARTS)
    assert [r.success for r in results] == [False, False]


def test_the_per_start_wrapper_propagates_a_settings_error() -> None:
    progress = MultiStartProgressTracker(n_starts=2, enable_progress_bar=False)
    with pytest.raises(InstrumentSettingsError):
        _run_start_safely(0, _STARTS[0], _settings_error, progress)


def test_the_per_start_wrapper_still_survives_a_bad_start() -> None:
    progress = MultiStartProgressTracker(n_starts=2, enable_progress_bar=False)
    assert not _run_start_safely(0, _STARTS[0], _bad_start, progress).success


@pytest.mark.parametrize("n_workers", [1, 2])
def test_multistart_raises_when_the_configured_dt_is_missing(
    monkeypatch: pytest.MonkeyPatch, n_workers: int
) -> None:
    monkeypatch.setattr(core_module, "HAS_MULTISTART", True)
    config = axes._config(
        {
            "optimization": {
                "nlsq": {"multi_start": {"enable": True, "n_starts": 2, "n_workers": n_workers}}
            }
        }
    )
    config.config["analyzer_parameters"].pop("dt")
    with pytest.raises(InstrumentSettingsError, match="analyzer_parameters.dt"):
        fit_nlsq_multistart(axes._data(), config)
