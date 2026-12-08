"""A two_component config that sets ``x_scale_map`` is told it has no effect."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from xpcsjax.optimization import nlsq
from xpcsjax.utils import logging as xlog


@pytest.mark.parametrize("scale_map", [{"D0_ref": 2.0}, None], ids=["set", "unset"])
def test_x_scale_map_warns_only_when_set(monkeypatch, scale_map):
    warnings: list[str] = []
    real_get_logger = xlog.get_logger
    stub = SimpleNamespace(warning=lambda msg, *a: warnings.append(msg % a))
    # Stub the dispatcher's logger only: a module imported during the call would
    # otherwise keep the stub as its module-level logger.
    monkeypatch.setattr(
        xlog,
        "get_logger",
        lambda name=None, *a, **k: (
            stub if name == nlsq.__name__ else real_get_logger(name, *a, **k)
        ),
    )
    config = SimpleNamespace(
        config={
            "analysis_mode": "two_component",
            "analyzer_parameters": {
                "dt": 0.1,
                "time_unit": "seconds",
                "frame_step": 1,
                "start_frame": 1,
                "end_frame": 16,
                "scattering": {"wavevector_q": 0.0054},
                "geometry": {"stator_rotor_gap": 2.0e6},
            },
            "optimization": {"nlsq": {"x_scale_map": scale_map}},
        }
    )

    with pytest.raises(KeyError, match="c2"):  # no data: the dispatcher stops after the config
        nlsq._fit_nlsq_heterodyne({}, config)

    assert [w for w in warnings if "x_scale_map" in w] == warnings
    assert len(warnings) == (1 if scale_map else 0)
