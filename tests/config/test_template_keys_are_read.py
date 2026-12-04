"""Shipped templates must not advertise QC keys that no code reads.

``phi_filtering.quality_control.*``, ``quality_control.angle_quality`` and
``quality_control.multi_angle_validation`` were never read by any reader in
``xpcsjax/``; they promised checks that never ran. The keys the quality
controller does read (``quality_control.enabled`` and its siblings) are kept.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

import xpcsjax.config
from xpcsjax.config import ConfigManager

_TEMPLATE_DIR = Path(xpcsjax.config.__file__).parent / "templates"
_QC_ENABLED = {
    "laminar_flow": True,
    "two_component": True,
    "static_isotropic": False,
    "static_anisotropic": False,
}
_REMOVED_KEYS = {
    "min_angles_required",
    "max_angle_spread",
    "validate_coverage",
    "require_orthogonal_angles",
    "angle_quality",
    "multi_angle_validation",
}


def _load(mode: str) -> dict[str, Any]:
    path = _TEMPLATE_DIR / f"xpcsjax_{mode}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _keys(node: Any) -> set[str]:
    if isinstance(node, dict):
        return set(node) | {k for v in node.values() for k in _keys(v)}
    if isinstance(node, list):
        return {k for v in node for k in _keys(v)}
    return set()


@pytest.mark.parametrize("mode", sorted(_QC_ENABLED))
def test_removed_qc_keys_absent_from_templates(mode: str) -> None:
    parsed = _load(mode)
    found = _keys(parsed) & _REMOVED_KEYS
    assert not found, sorted(found)
    assert "quality_control" not in parsed["phi_filtering"]


@pytest.mark.parametrize("mode", sorted(_QC_ENABLED))
def test_templates_load_through_config_manager(mode: str) -> None:
    parsed = _load(mode)
    ConfigManager(config_override=parsed)
    assert parsed["quality_control"]["enabled"] is _QC_ENABLED[mode]
