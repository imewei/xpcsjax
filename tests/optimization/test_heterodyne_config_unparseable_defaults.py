"""NLSQConfig.from_dict: an unparseable scalar falls back to the field's dataclass default."""

from __future__ import annotations

import pytest

from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig


@pytest.mark.parametrize("bad", ["abc", float("nan"), float("inf")])
def test_unparseable_numeric_uses_dataclass_default(bad):
    default = NLSQConfig()
    cfg = NLSQConfig.from_dict({"max_recovery_attempts": bad, "max_iterations": bad})
    assert cfg.max_recovery_attempts == default.max_recovery_attempts == 3
    assert cfg.max_iterations == default.max_iterations


def test_unparseable_bool_uses_dataclass_default():
    assert NLSQConfig().enable_recovery is True
    assert NLSQConfig.from_dict({"enable_recovery": "maybe"}).enable_recovery is True


def test_anti_degeneracy_regularization_mode_null_and_unknown():
    from xpcsjax.optimization.nlsq.anti_degeneracy_controller import AntiDegeneracyConfig

    def mode(reg):
        return AntiDegeneracyConfig.from_dict({"regularization": reg}).regularization_mode

    assert mode({"mode": None}) == "relative"
    assert mode({"mode": "absolute"}) == "absolute"
    assert mode({"enable": False, "mode": "bogus"}) == "none"
    with pytest.raises(ValueError, match="regularization.mode"):
        mode({"mode": "relatve"})
