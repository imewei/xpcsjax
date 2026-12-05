"""A36: past the depth cap the JSON log must not leak the unsanitized subtree."""

import json
import logging

from xpcsjax.utils.logging import JSONFormatter, _json_safe

SECRET = "synthetic-secret-marker"


def _nested(depth, leaf):
    obj = leaf
    for _ in range(depth):
        obj = {"nested": obj}
    return obj


def test_deep_nesting_does_not_leak_secret_values():
    out = _json_safe(_nested(25, {"api_token": SECRET}))
    assert SECRET not in json.dumps(out)
    assert "<truncated" in json.dumps(out)


def test_formatter_output_is_valid_json_without_the_secret():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "msg", None, None)
    record.context = _nested(25, {"api_token": SECRET})
    text = JSONFormatter().format(record)
    assert SECRET not in text
    json.loads(text)


def test_shallow_redaction_unchanged():
    out = _json_safe(_nested(3, {"api_token": SECRET, "ok": 1}))
    assert out["nested"]["nested"]["nested"] == {"api_token": "***REDACTED***", "ok": 1}
