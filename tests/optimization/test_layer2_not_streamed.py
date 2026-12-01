"""The layer 2 streaming branch carries no "not streamed" record (#98)."""

import logging

from tests.optimization.test_observed_row_count import _fit, _masked_sigma


def test_layer2_result_carries_no_not_streamed_record(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING):
        result = _fit(monkeypatch, "layer2", _masked_sigma(), n_tile=1)

    for key in ("data_streamed", "not_streamed_reason", "fallback_occurred"):
        assert key not in result.device_info
    assert "all data at once" not in caplog.text


def test_whitened_result_has_no_such_record(monkeypatch):
    result = _fit(monkeypatch, "whitened", _masked_sigma(), n_tile=1)

    assert "data_streamed" not in result.device_info
    assert "not_streamed_reason" not in result.device_info
