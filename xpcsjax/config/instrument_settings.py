"""Instrument settings: read from the configuration, never supplied by code.

``dt``, ``start_frame``, ``end_frame``, ``frame_step``, ``time_unit``,
``scattering.wavevector_q`` and (``laminar_flow`` only) ``geometry.stator_rotor_gap``
describe the experiment. A wrong guess gives wrong physics without any error,
so a missing or invalid value is an error that names the key, and no code
substitutes a number.

``require_instrument_settings`` is the one checker. It is pure (no logging, no
I/O, no environment) and accepts a :class:`~xpcsjax.config.manager.ConfigManager`,
a mapping, or parsed JSON. File extent (an ``end_frame`` beyond the data file)
is checked where the file is read, not here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "NO_GAP_KERNEL_ARG",
    "InstrumentSettings",
    "InstrumentSettingsError",
    "instrument_problems",
    "require_instrument_settings",
]

_AP = "analyzer_parameters"
KEY_DT = f"{_AP}.dt"
KEY_START = f"{_AP}.start_frame"
KEY_END = f"{_AP}.end_frame"
KEY_STEP = f"{_AP}.frame_step"
KEY_UNIT = f"{_AP}.time_unit"
KEY_Q = f"{_AP}.scattering.wavevector_q"
KEY_GAP = f"{_AP}.geometry.stator_rotor_gap"
KEY_MODE = "analysis_mode"

# Old location -> accepted key. Present and non-blank is an error, never a fallback.
_OLD_LOCATIONS: tuple[tuple[str, str], ...] = (
    ("dt", KEY_DT),
    ("experimental_data.dt", KEY_DT),
    ("temporal.dt", KEY_DT),
    (f"{_AP}.temporal.dt", KEY_DT),
    ("temporal.t_start", KEY_START),
    ("temporal.start_frame", KEY_START),
    (f"{_AP}.temporal.start_frame", KEY_START),
    ("temporal.time_length", KEY_END),
    ("temporal.end_frame", KEY_END),
    (f"{_AP}.temporal.end_frame", KEY_END),
    (f"{_AP}.temporal.frame_step", KEY_STEP),
    (f"{_AP}.temporal.time_unit", KEY_UNIT),
    ("scattering.wavevector_q", KEY_Q),
    (f"{_AP}.wavevector_q", KEY_Q),
    ("experimental_data.geometry.stator_rotor_gap", KEY_GAP),
    ("geometry.stator_rotor_gap", KEY_GAP),
)

_ABSENT: Any = object()

#: Kernel argument for ``L`` in modes without a shear term (static, two_component).
#: The kernels take a float ``L`` but only the shear term reads it; this is not an
#: instrument value and is never used for ``laminar_flow``.
NO_GAP_KERNEL_ARG = 0.0


@dataclass(frozen=True)
class InstrumentSettings:
    """Validated instrument settings. ``q`` is the configured ``wavevector_q``."""

    dt: float
    start_frame: int
    end_frame: int
    q: float
    gap: float | None
    frame_step: int = 1
    time_unit: str = "seconds"

    @property
    def n_frames(self) -> int:
        """Number of frames in the inclusive window ``[start_frame, end_frame]``."""
        return self.end_frame - self.start_frame + 1


class InstrumentSettingsError(ValueError):
    """Instrument settings are missing, invalid or in an old location.

    ``missing``/``invalid``/``structural`` hold one human-readable entry each;
    every problem found is reported at once.
    """

    def __init__(
        self,
        missing: tuple[str, ...] = (),
        invalid: tuple[str, ...] = (),
        structural: tuple[str, ...] = (),
    ) -> None:
        self.missing = missing
        self.invalid = invalid
        self.structural = structural
        parts: list[str] = []
        if missing:
            parts.append("missing: " + ", ".join(missing))
        if invalid:
            parts.append("invalid: " + "; ".join(invalid))
        if structural:
            parts.append("old key location: " + "; ".join(structural))
        super().__init__(
            "Instrument settings must come from the configuration — " + " | ".join(parts)
        )

    def __reduce__(self) -> tuple[type[InstrumentSettingsError], tuple[Any, ...]]:
        """Rebuild from the three fields, not from ``args`` (which holds only the message).

        The default would pass the message as ``missing``, so an error raised in a worker
        process reached the parent with a garbled message.
        """
        return (type(self), (self.missing, self.invalid, self.structural))


def _as_mapping(config: Any) -> Mapping[str, Any]:
    inner = getattr(config, "config", config)
    if not isinstance(inner, Mapping):
        raise TypeError(
            f"configuration must be a ConfigManager or a mapping, got {type(config).__name__}"
        )
    return inner


def _lookup(cfg: Mapping[str, Any], dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _ABSENT
        node = node[part]
    return node


def _blank(value: Any) -> bool:
    return value is _ABSENT or value is None or (isinstance(value, str) and not value.strip())


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _resolve_mode(cfg: Mapping[str, Any], analysis_mode: str | None) -> str | None:
    raw = analysis_mode if analysis_mode is not None else cfg.get(KEY_MODE)
    if not isinstance(raw, str) or not raw.strip():
        return None
    from xpcsjax.config.parameter_registry import AnalysisMode

    try:
        return AnalysisMode.parse(raw.strip(), allow_bare_static=True).value
    except ValueError:
        return None


def instrument_problems(
    config: Any, analysis_mode: str | None = None, *, need_gap: bool | None = None
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return ``(missing, invalid, structural)`` without raising.

    An empty triple means the settings are complete and valid. ``(missing, (), ())``
    with nothing else is an *incomplete draft*; anything in ``invalid`` or
    ``structural`` is an invalid configuration.

    ``need_gap`` overrides the mode rule (gap required for ``laminar_flow`` only);
    a caller that never uses the gap (the data loader) passes ``False``, which
    also makes the analysis mode optional.
    """
    cfg = _as_mapping(config)
    missing: list[str] = []
    invalid: list[str] = []
    structural: list[str] = []

    for old, new in _OLD_LOCATIONS:
        if not _blank(_lookup(cfg, old)):
            structural.append(f"'{old}' is no longer read; use '{new}'")

    mode = _resolve_mode(cfg, analysis_mode)
    if mode is None and need_gap is None:
        raw = analysis_mode if analysis_mode is not None else cfg.get(KEY_MODE)
        if _blank(raw):
            missing.append(KEY_MODE)
        else:
            invalid.append(f"{KEY_MODE}={raw!r} is not a known analysis mode")

    def number(key: str, *, positive: bool = True) -> float | None:
        v = _lookup(cfg, key)
        if _blank(v):
            missing.append(key)
            return None
        try:
            ok = _is_number(v) and math.isfinite(v) and not (positive and v <= 0)
        except OverflowError:  # an int too large for a float is not a usable setting
            ok = False
        if not ok:
            invalid.append(f"{key}={v!r} must be a finite number > 0")
            return None
        return float(v)

    def integer(key: str) -> int | None:
        v = _lookup(cfg, key)
        if _blank(v):
            missing.append(key)
            return None
        if not isinstance(v, int) or isinstance(v, bool):
            invalid.append(f"{key}={v!r} must be an integer")
            return None
        return v

    number(KEY_DT)
    start = integer(KEY_START)
    end = integer(KEY_END)
    if start is not None and start < 1:
        invalid.append(f"{KEY_START}={start} must be >= 1 (1-indexed)")
        start = None
    if end is not None:
        if end <= 0:
            invalid.append(
                f"{KEY_END}={end} must be a positive frame number (the -1 'all frames' sentinel is not accepted)"
            )
        elif start is not None and end <= start:
            invalid.append(f"{KEY_END}={end} must be greater than {KEY_START}={start}")

    step = integer(KEY_STEP)
    if step is not None and step != 1:
        invalid.append(f"{KEY_STEP}={step} must be 1 (frame subsampling is not supported)")
    unit = _lookup(cfg, KEY_UNIT)
    if _blank(unit):
        missing.append(KEY_UNIT)
    elif unit != "seconds":
        invalid.append(f"{KEY_UNIT}={unit!r} must be 'seconds'")

    number(KEY_Q)
    if need_gap if need_gap is not None else mode == "laminar_flow":
        number(KEY_GAP)

    return tuple(missing), tuple(invalid), tuple(structural)


def require_instrument_settings(
    config: Any, analysis_mode: str | None = None, *, need_gap: bool | None = None
) -> InstrumentSettings:
    """Return the validated settings or raise :class:`InstrumentSettingsError`.

    ``analysis_mode`` overrides the configuration's mode. The gap is required for
    ``laminar_flow`` only; outside it, ``gap`` is ``None`` and any configured gap
    is ignored.
    """
    missing, invalid, structural = instrument_problems(config, analysis_mode, need_gap=need_gap)
    if missing or invalid or structural:
        raise InstrumentSettingsError(missing, invalid, structural)
    cfg = _as_mapping(config)
    mode = _resolve_mode(cfg, analysis_mode)
    gap_used = need_gap if need_gap is not None else mode == "laminar_flow"
    return InstrumentSettings(
        dt=float(_lookup(cfg, KEY_DT)),
        start_frame=int(_lookup(cfg, KEY_START)),
        end_frame=int(_lookup(cfg, KEY_END)),
        q=float(_lookup(cfg, KEY_Q)),
        gap=float(_lookup(cfg, KEY_GAP)) if gap_used else None,
        frame_step=int(_lookup(cfg, KEY_STEP)),
        time_unit=str(_lookup(cfg, KEY_UNIT)),
    )
