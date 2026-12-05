"""Unrepresentable numbers must be reported, not raised (audit A03)."""

import pytest

from xpcsjax.config.instrument_settings import (
    KEY_DT,
    KEY_GAP,
    KEY_Q,
    InstrumentSettingsError,
    instrument_problems,
    require_instrument_settings,
)


@pytest.mark.parametrize("key", [KEY_DT, KEY_Q, KEY_GAP])
def test_integer_too_large_for_float_is_invalid_not_an_exception(key):
    cfg = {"analyzer_parameters": {"dt": 0.1, "scattering": {"wavevector_q": 0.005},
                                   "geometry": {"stator_rotor_gap": 5e5}}}
    node = cfg
    *parents, leaf = key.split(".")
    for part in parents:
        node = node[part]
    node[leaf] = 10**400
    _, invalid, _ = instrument_problems(cfg, need_gap=True)
    assert any(item.startswith(f"{key}=") for item in invalid), invalid


def test_require_instrument_settings_raises_the_documented_error():
    with pytest.raises(InstrumentSettingsError):
        require_instrument_settings({"analyzer_parameters": {"dt": 10**400}}, need_gap=False)
