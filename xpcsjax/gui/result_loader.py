"""Read a persisted NLSQ result directory into a lightweight summary.

JAX-free: stdlib only. The GUI process loads this in-process to display a fit's
outcome without touching the worker-side numerical stack.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

_RESULT_JSON = "nlsq_result.json"


@dataclass(frozen=True)
class ResultSummary:
    """A display-ready summary of a completed fit (parsed from nlsq_result.json)."""

    result_dir: Path
    success: bool
    convergence_status: str
    chi_squared: float | None
    reduced_chi_squared: float | None
    quality_flag: str
    # None where the persisted value was non-finite (NaN/Inf, which
    # save_results_json coerces to JSON null for a diverged/degenerate fit) OR
    # missing/malformed in the JSON. Either way the key is kept present (not
    # dropped) so a caller can flag the failure instead of a parameter
    # silently vanishing from the table.
    parameters: dict[str, float | None]
    # Per-parameter uncertainty (None where the fit reported none). Defaulted so
    # existing direct ResultSummary(...) constructions (F/G tests) stay valid.
    uncertainties: dict[str, float | None] = field(default_factory=dict)
    # NLSQ diagnostics block (anti-degeneracy layer activations, etc.). Defaulted so
    # existing direct ResultSummary(...) constructions stay valid.
    diagnostics: dict = field(default_factory=dict)
    scaling_phi_deg: tuple[float, ...] = ()


def _as_float(value: object) -> float | None:
    """Coerce a JSON number to float, or None for null/non-numeric."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except OverflowError:
            return None
    return None


def load_result_summary(result_dir: str | Path) -> ResultSummary | None:
    """Load ``<result_dir>/nlsq_result.json`` into a :class:`ResultSummary`.

    Returns ``None`` (never raises) when the file is absent or unreadable, so the
    GUI can degrade gracefully on a partial or missing result.
    """
    result_dir = Path(result_dir)
    json_path = result_dir / _RESULT_JSON
    if not json_path.is_file():
        return None
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None

    meta_raw = payload.get("metadata")
    meta = meta_raw if isinstance(meta_raw, dict) else {}
    params_raw = payload.get("parameters")
    params_blob = params_raw if isinstance(params_raw, dict) else {}
    # A None value here means the persisted "value" was non-finite (NaN/Inf ->
    # JSON null) OR missing/non-numeric -- either way keep the key so the
    # failure is visible instead of the row disappearing from the table.
    parameters = {
        str(name): _as_float(info.get("value"))
        for name, info in params_blob.items()
        if isinstance(info, dict)
    }
    uncertainties = {
        str(name): _as_float(info.get("uncertainty"))
        for name, info in params_blob.items()
        if isinstance(info, dict)
    }

    # Coerce a non-dict (e.g. null) nlsq_diagnostics to {} — symmetric with the
    # metadata/parameters guards above — so a partial/external result JSON never
    # yields a non-dict diagnostics that crashes the inspector on iteration.
    diag_raw = meta.get("nlsq_diagnostics", {})
    diagnostics = diag_raw if isinstance(diag_raw, dict) else {}
    axis_raw = payload.get("scaling_phi_deg")
    axis = tuple(map(_as_float, axis_raw)) if isinstance(axis_raw, list) else ()
    scaling_phi_deg = tuple(value for value in axis if value is not None and math.isfinite(value))
    if len(scaling_phi_deg) != len(axis):
        scaling_phi_deg = ()
    return ResultSummary(
        result_dir=result_dir,
        success=bool(meta.get("success", False)),
        convergence_status=str(meta.get("convergence_status", "unknown")),
        chi_squared=_as_float(meta.get("chi_squared")),
        reduced_chi_squared=_as_float(meta.get("reduced_chi_squared")),
        quality_flag=str(meta.get("quality_flag", "")),
        parameters=parameters,
        uncertainties=uncertainties,
        diagnostics=diagnostics,
        scaling_phi_deg=scaling_phi_deg,
    )
