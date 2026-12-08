"""Small shared helpers deduplicated across ``wrapper.py`` and ``adapter.py``.

``get_physical_param_names`` used to be hardcoded three times (``wrapper.py``,
``adapter.py``, ``core.py``) even though
:mod:`xpcsjax.config.parameter_registry` already owns parameter names/bounds
as the single source of truth (see root ``CLAUDE.md``). ``extract_nlsq_settings``
used to be a byte-identical copy on ``NLSQWrapper`` and ``NLSQAdapter``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from xpcsjax.config.types import dict_section

if TYPE_CHECKING:
    from xpcsjax.config.parameter_registry import AnalysisMode

__all__ = ["diagnostics_flag", "extract_nlsq_settings", "get_physical_param_names"]


def diagnostics_flag(section: dict[str, Any], default: bool) -> bool:
    """Read the diagnostics switch: ``enabled`` (template spelling) beats legacy ``enable``."""
    return bool(section.get("enabled", section.get("enable", default)))


def get_physical_param_names(analysis_mode: AnalysisMode) -> list[str]:
    """Physical parameter names for an analysis mode.

    Delegates to :func:`xpcsjax.config.parameter_registry.get_param_names`
    instead of duplicating its name lists a third time.
    """
    from xpcsjax.config.parameter_registry import get_param_names

    return get_param_names(analysis_mode)


def extract_nlsq_settings(config: Any) -> dict[str, Any]:
    """Return the ``optimization.nlsq`` settings sub-tree from ``config`` (if any).

    Accepts either a ``ConfigManager``-like object (``.config`` dict attr) or
    a plain dict. Each level goes through
    :func:`xpcsjax.config.types.dict_section`, so a null or non-mapping
    ``optimization`` / ``nlsq`` section degrades to defaults (with a warning)
    instead of raising ``AttributeError`` on the next ``.get()``. This is the
    one parser of that parent path; callers must not re-read it.
    """
    config_dict = None
    if hasattr(config, "config") and isinstance(config.config, dict):
        config_dict = config.config
    elif isinstance(config, dict):
        config_dict = config

    if not config_dict:
        return {}

    nlsq_settings = dict_section(dict_section(config_dict, "optimization"), "nlsq")
    return cast(dict[str, Any], nlsq_settings)
