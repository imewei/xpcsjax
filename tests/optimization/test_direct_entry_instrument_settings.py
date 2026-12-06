"""dt and the gap L come from the configuration at every direct entry, not from the data.

Codex review of PR #138: ``NLSQWrapper.fit`` and the stratified chunks read both from the data,
and the cached laminar model defaulted the gap to 1.0.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from tests.optimization.test_fixed_parameters_integration import DT, L, _config, _synthetic_data
from xpcsjax.config import ConfigManager
from xpcsjax.config.instrument_settings import InstrumentSettingsError
from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.nlsq.adapter import get_or_create_model
from xpcsjax.optimization.nlsq.core import _normalize_data_to_object
from xpcsjax.optimization.nlsq.strategies.residual import require_configured_instrument_settings
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

_LOG = logging.getLogger(__name__)


class _StopError(Exception):
    pass


def _wrapper_fit_sees(data_dt, data_L):
    """Run ``NLSQWrapper.fit`` up to stratification; return the (dt, L) it hands on."""
    config = ConfigManager(config_override=_config())
    data = _normalize_data_to_object(_synthetic_data(), config, _LOG)
    data.dt, data.L = data_dt, data_L  # a data-carried value that disagrees with the config
    seen = {}
    wrapper = NLSQWrapper()

    def capture(d, *args, **kwargs):
        seen["dt"], seen["L"] = d.dt, d.L
        raise _StopError

    wrapper._apply_stratification_if_needed = capture  # type: ignore[method-assign]
    with pytest.raises(_StopError):
        wrapper.fit(data, config, analysis_mode=AnalysisMode.LAMINAR_FLOW)
    return seen


def test_direct_wrapper_fit_uses_the_configured_dt_and_gap():
    assert _wrapper_fit_sees(0.2, 1.0) == {"dt": DT, "L": L}


def test_direct_wrapper_fit_needs_the_configured_gap_for_laminar_flow():
    config = ConfigManager(config_override=_config())
    config.config["analyzer_parameters"]["geometry"].pop("stator_rotor_gap")
    data = _normalize_data_to_object(
        _synthetic_data(), ConfigManager(config_override=_config()), _LOG
    )
    with pytest.raises(InstrumentSettingsError, match="stator_rotor_gap"):
        NLSQWrapper().fit(data, config, analysis_mode=AnalysisMode.LAMINAR_FLOW)


def _chunk(dt, gap):
    return SimpleNamespace(dt=dt, L=gap)


def test_chunks_must_carry_the_configured_settings():
    good = SimpleNamespace(chunks=[_chunk(DT, L), _chunk(DT, L)])
    require_configured_instrument_settings(good, DT, L)
    with pytest.raises(InstrumentSettingsError, match="dt=0.2"):
        require_configured_instrument_settings(SimpleNamespace(chunks=[_chunk(0.2, L)]), DT, L)
    with pytest.raises(InstrumentSettingsError, match="L=1.0"):
        require_configured_instrument_settings(SimpleNamespace(chunks=[_chunk(DT, 1.0)]), DT, L)
    with pytest.raises(InstrumentSettingsError):  # a chunk without dt is not the configured one
        require_configured_instrument_settings(SimpleNamespace(chunks=[_chunk(None, L)]), DT, L)
    flat = SimpleNamespace(dt=0.2, L=L)  # rows without chunks hold the values themselves
    with pytest.raises(InstrumentSettingsError):
        require_configured_instrument_settings(flat, DT, L)


def test_cached_laminar_model_has_no_default_gap():
    phi = np.array([0.0, 90.0])
    with pytest.raises(ValueError, match="stator_rotor_gap"):
        get_or_create_model("laminar_flow", phi, 0.0237, dt=DT)
    # the static modes have no shear term and need no gap
    get_or_create_model("static_isotropic", phi, 0.0237, dt=DT)


def test_cached_laminar_model_depends_on_the_gap():
    phi = np.array([0.0, 90.0])
    _, f_a, _ = get_or_create_model("laminar_flow", phi, 0.0237, dt=DT, L=L)
    _, f_b, hit = get_or_create_model("laminar_flow", phi, 0.0237, dt=DT, L=2.0 * L)
    assert hit is False  # the gap is part of the cache key


def test_scaling_init_refuses_chunks_that_disagree_on_dt() -> None:
    """The estimate is built from the first chunk's dt, so a later chunk must carry the same."""
    from xpcsjax.config.instrument_settings import InstrumentSettingsError
    from xpcsjax.optimization.nlsq.parameter_utils import compute_consistent_per_angle_init

    def chunk(dt: float) -> SimpleNamespace:
        t = np.arange(4.0) * dt
        return SimpleNamespace(
            phi=np.array([0.0]),
            t1=t,
            t2=t,
            g2=np.ones(4),
            q=0.01,
            L=L,
            dt=dt,
        )

    data = SimpleNamespace(chunks=[chunk(DT), chunk(0.2)])
    with pytest.raises(InstrumentSettingsError, match="dt"):
        compute_consistent_per_angle_init(
            data, np.array([1.0e3, 0.5, 10.0]), ["D0", "alpha", "D_offset"]
        )
