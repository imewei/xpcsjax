"""A38: compute_c2 must not evaluate a range reduction unless DEBUG logging will use it."""

import logging

import numpy as np

from tests._instrument import fill_instrument_settings
from xpcsjax.core.homodyne_model import HomodyneModel


def _model():
    cfg = fill_instrument_settings({"analysis_mode": "static_isotropic"}, q=0.01, end_frame=8)
    return HomodyneModel(cfg)


PARAMS = np.array([100.0, 0.0, 10.0])


def test_empty_phi_batch_returns_empty_array():
    out = _model().compute_c2(PARAMS, np.array([], dtype=float))
    assert isinstance(out, np.ndarray) and out.shape[0] == 0 and out.dtype == np.float64


def _debug_caplog(caplog):
    from xpcsjax.core import homodyne_model

    return caplog.at_level(logging.DEBUG, logger=homodyne_model.logger.name)


def test_empty_phi_batch_with_debug_logging_enabled(caplog):
    with _debug_caplog(caplog):
        out = _model().compute_c2(PARAMS, np.array([], dtype=float))
    assert out.shape[0] == 0 and any("range: n/a" in r.getMessage() for r in caplog.records)


def test_nonempty_result_and_debug_range_log(caplog):
    with _debug_caplog(caplog):
        out = _model().compute_c2(PARAMS, np.array([0.0, 45.0]))
    assert out.shape == (2, 8, 8) and out.dtype == np.float64 and np.isfinite(out).all()
    assert any("range: [" in r.getMessage() for r in caplog.records)
