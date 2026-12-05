"""Headless config-loading and JAX-free validation service.

Provides config loading (``load_config``), template generation
(``get_template_config``), and in-process YAML validation
(``validate_config_dict``) without importing JAX or any xpcsjax engine module.
Uses ``ConfigManager``, ``ParameterRegistry``, ``AnalysisMode``, ``yaml``, and
``importlib.resources.files`` for packaged-template access.  Safe to call from
the GUI process in-process.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import yaml

from xpcsjax.config.instrument_settings import instrument_problems
from xpcsjax.config.manager import ConfigManager
from xpcsjax.config.parameter_registry import ParameterRegistry
from xpcsjax.config.types import AnalysisMode
from xpcsjax.utils.logging import get_logger

# Mode -> packaged template filename. Read directly via importlib.resources so we
# NEVER import xpcsjax.cli.config_generator (which imports ConfigManager -> JAX).
_TEMPLATE_FILES = {
    "static_isotropic": "xpcsjax_static_isotropic.yaml",
    "static_anisotropic": "xpcsjax_static_anisotropic.yaml",
    "laminar_flow": "xpcsjax_laminar_flow.yaml",
    "two_component": "xpcsjax_two_component.yaml",
}

logger = get_logger(__name__)


def load_config(
    path: str | Path,
    *,
    mode: str | None = None,
    output_dir: str | Path | None = None,
) -> ConfigManager:
    """Load a YAML/JSON config and apply the mode + output-dir overrides.

    Parameters
    ----------
    path : str or pathlib.Path
        Config file path.
    mode : str, optional
        Overrides ``analysis_mode`` (re-normalized after the write).
    output_dir : str or pathlib.Path, optional
        Overrides the canonical ``output.directory`` schema key.

    Returns
    -------
    ConfigManager
        Manager holding the merged effective config.
    """
    logger.info("Loading configuration from %s", path)
    config_manager = ConfigManager(str(path))

    config = config_manager.config
    if not isinstance(config, dict):
        logger.warning(
            "config_manager.config is not a dict (%s); mode/output_dir overrides skipped.",
            type(config).__name__,
        )
        return config_manager

    if mode is not None:
        old_mode = config.get("analysis_mode")
        config["analysis_mode"] = mode
        if old_mode != mode:
            logger.info("Override: analysis_mode = %s (was %s)", mode, old_mode)
        # _normalize_analysis_mode is unconditionally defined on ConfigManager
        # (the only real caller always constructs a genuine instance) -- no
        # AttributeError guard needed, and one here would risk swallowing a
        # genuine bug raised from inside the method's own call chain.
        config_manager._normalize_analysis_mode()

    if output_dir is not None:
        out = config.setdefault("output", {})
        if not isinstance(out, dict):  # pragma: no cover — defensive
            out = {}
            config["output"] = out
        old = out.get("directory")
        out["directory"] = str(output_dir)
        logger.info("Override: output.directory = %s (was %s)", output_dir, old)

    return config_manager


@dataclass(frozen=True)
class ValidationReport:
    """JAX-free outcome of validating a config dict.

    Attributes
    ----------
    ok : bool
        ``True`` when there are no errors.
    errors : list of str
        Hard validation failures (unknown mode, out-of-bounds value, length mismatch).
    warnings : list of str
        Soft issues (parameter name not used by the selected mode).
    incomplete : list of str
        Instrument-setting keys that are blank or absent. A draft with blanks is
        not an error (``ok`` stays ``True``); a fit on it fails naming them.
    """

    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    incomplete: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        """``"invalid"`` (errors), ``"incomplete"`` (blanks only) or ``"valid"``."""
        if self.errors or not self.ok:
            return "invalid"
        return "incomplete" if self.incomplete else "valid"


def available_modes() -> list[str]:
    """Return the four known analysis-mode strings.

    Returns
    -------
    list of str
        The four mode strings: ``static_anisotropic``, ``static_isotropic``,
        ``laminar_flow``, ``two_component``.
    """
    return [m.value for m in AnalysisMode]


def template_dict(mode: str) -> dict:
    """Load the packaged YAML template for *mode* (JAX-free; raises on unknown mode).

    Parameters
    ----------
    mode : str
        One of the four known analysis modes.

    Returns
    -------
    dict
        Parsed YAML template content.

    Raises
    ------
    ValueError
        If *mode* is not one of the four known modes.
    """
    if mode not in _TEMPLATE_FILES:
        raise ValueError(f"unknown mode: {mode!r} (expected one of {available_modes()})")
    path = files("xpcsjax.config") / "templates" / _TEMPLATE_FILES[mode]
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def validate_config(config: dict) -> ValidationReport:
    """Validate a config dict JAX-free against the registry.

    Honors the template schema ``initial_parameters.{parameter_names, values}``.
    Bounds use the registry's per-name global bounds (``get_bounds``); config-level
    ``parameter_space.bounds`` overrides are the fit-time authority, so this is a
    lightweight editor sanity check, not the final bounds resolution.

    Parameters
    ----------
    config : dict
        Parsed config dict (e.g. from ``load_config`` or ``yaml.safe_load``).

    Returns
    -------
    ValidationReport
        Frozen report with ``ok``, ``errors``, and ``warnings``.
    """
    errors: list[str] = []
    warnings: list[str] = []

    try:
        mode_value = config.get("analysis_mode")
        mode_enum = AnalysisMode(mode_value if isinstance(mode_value, str) else "")
    except ValueError:
        return ValidationReport(
            ok=False,
            errors=[
                f"unknown analysis_mode: {config.get('analysis_mode')!r} "
                f"(expected one of {available_modes()})"
            ],
        )

    missing, invalid, structural = instrument_problems(config, mode_enum.value)
    errors.extend(invalid)
    errors.extend(structural)

    registry = ParameterRegistry()
    expected = set(registry.get_all_param_names(mode_enum, include_scaling=False))

    ip = config.get("initial_parameters")
    if not isinstance(ip, dict):
        # A malformed scalar (e.g. ``initial_parameters: invalid``) parses fine
        # but is not a section — report it instead of raising AttributeError.
        if ip is not None:
            errors.append("initial_parameters must be a mapping (got a scalar)")
        ip = {}
    raw_names = ip.get("parameter_names")
    if raw_names is None:
        raw_names = []
    if not isinstance(raw_names, (list, tuple)) or not all(isinstance(n, str) for n in raw_names):
        # A bare string would otherwise be split into characters below.
        errors.append("initial_parameters.parameter_names must be a list of strings")
        return ValidationReport(
            ok=False, errors=errors, warnings=warnings, incomplete=list(missing)
        )
    names = list(raw_names)
    values = ip.get("values")

    for name in names:
        if name not in expected:  # mode-specific membership (e.g. v_beta vs beta)
            warnings.append(f"parameter {name!r} is not used by mode {mode_enum.value}")

    if isinstance(values, list):
        if len(values) != len(names):
            errors.append(
                f"initial_parameters.values has {len(values)} entries "
                f"but parameter_names has {len(names)}"
            )
        for name, value in zip(names, values, strict=False):
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError):  # OverflowError: int beyond float range
                errors.append(f"{name}: value {value!r} is not numeric")
                continue
            if name in expected:
                lo, hi = registry.get_bounds(name)
                if not (lo <= numeric <= hi):
                    errors.append(f"{name}={numeric} is outside bounds ({lo}, {hi})")
    elif values is not None:
        errors.append("initial_parameters.values must be a list (got a scalar)")

    return ValidationReport(
        ok=not errors, errors=errors, warnings=warnings, incomplete=list(missing)
    )
