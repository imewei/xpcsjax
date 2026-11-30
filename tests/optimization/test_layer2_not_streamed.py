"""The layer 2 streaming branch records that the data were not streamed (#88)."""

import logging

from tests.optimization.test_observed_row_count import _fit, _masked_sigma


def test_layer2_result_records_that_data_were_not_streamed(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING):
        result = _fit(monkeypatch, "layer2", _masked_sigma(), n_tile=1)

    assert result.device_info["data_streamed"] is False
    assert "all data at once" in result.device_info["not_streamed_reason"]
    assert "fallback_occurred" not in result.device_info
    assert "all data at once" in caplog.text


def test_whitened_result_has_no_such_record(monkeypatch):
    result = _fit(monkeypatch, "whitened", _masked_sigma(), n_tile=1)

    assert "data_streamed" not in result.device_info
    assert "not_streamed_reason" not in result.device_info
