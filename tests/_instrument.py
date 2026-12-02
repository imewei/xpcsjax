"""Test helper: fill the instrument settings a blank template no longer supplies.

The shipped templates leave dt, frames, q and the gap blank (the code supplies no
values). Tests that start from a template call :func:`fill_instrument_settings`
to state the experiment explicitly instead of inheriting a hidden default.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

import xpcsjax

if TYPE_CHECKING:
    from xpcsjax.config.instrument_settings import InstrumentSettings

TEST_DT = 0.1
TEST_Q = 0.0237
TEST_GAP = 2000000.0
TEST_FRAMES = (1, 1000)

_TEMPLATES = Path(xpcsjax.__file__).parent / "config" / "templates"


def fill_instrument_settings(config: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """Fill blank/absent instrument settings in *config* (in place) and return it.

    ``overrides`` may set ``dt``, ``start_frame``, ``end_frame``, ``q`` or ``gap``.
    Values already present and non-null are kept.
    """
    ap = config.setdefault("analyzer_parameters", {}) or {}
    config["analyzer_parameters"] = ap
    wanted = {
        "dt": overrides.get("dt", TEST_DT),
        "start_frame": overrides.get("start_frame", TEST_FRAMES[0]),
        "end_frame": overrides.get("end_frame", TEST_FRAMES[1]),
        "frame_step": 1,
        "time_unit": "seconds",
    }
    for key, value in wanted.items():
        if ap.get(key) is None:
            ap[key] = value
    scat = ap.get("scattering") or {}
    ap["scattering"] = scat
    if scat.get("wavevector_q") is None:
        scat["wavevector_q"] = overrides.get("q", TEST_Q)
    if config.get("analysis_mode") == "laminar_flow":
        geo = ap.get("geometry") or {}
        ap["geometry"] = geo
        if geo.get("stator_rotor_gap") is None:
            geo["stator_rotor_gap"] = overrides.get("gap", TEST_GAP)
    return config


def template_config(mode: str, **overrides: Any) -> dict[str, Any]:
    """Return the packaged template for *mode* with the instrument settings filled."""
    raw = yaml.safe_load((_TEMPLATES / f"xpcsjax_{mode}.yaml").read_text(encoding="utf-8"))
    return fill_instrument_settings(copy.deepcopy(raw), **overrides)


def loader_settings(
    *,
    dt: float = TEST_DT,
    q: float = TEST_Q,
    start_frame: int = TEST_FRAMES[0],
    end_frame: int = TEST_FRAMES[1],
) -> InstrumentSettings:
    """Settings for a loader built with ``__new__`` (no config file to read)."""
    from xpcsjax.config.instrument_settings import InstrumentSettings

    return InstrumentSettings(dt=dt, start_frame=start_frame, end_frame=end_frame, q=q, gap=None)
