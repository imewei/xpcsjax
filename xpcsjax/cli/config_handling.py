"""Configuration loading and CLI override merging for the xpcsjax CLI.

xpcsjax's :class:`~xpcsjax.config.manager.ConfigManager` differs from
heterodyne's in three ways that matter here:

* Constructor-based loading (``ConfigManager(str(path))``) rather than a
  ``from_yaml()`` classmethod.
* Direct dict access via ``cfg.config[...]`` rather than nested mutator
  helpers like heterodyne's ``update_optimization_config(group, key, value)``.
* ``update_config(key, value)`` for top-level updates only — nested
  optimization settings are written directly via ``cfg.config["optimization"][...]``.

This module wraps the resulting style into a single
``load_and_merge_config(yaml_path, args)`` call.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import yaml as _yaml

from xpcsjax.config.heterodyne_parameter_space import (
    _REGISTRY_ALIAS,
    HeterodyneParameterSpace,
    _canonical,
)
from xpcsjax.config.manager import ConfigManager
from xpcsjax.config.parameter_manager import ParameterManager
from xpcsjax.config.types import PARAMETER_NAME_MAPPING
from xpcsjax.service.config import load_config as _service_load_config
from xpcsjax.utils.logging import get_logger
from xpcsjax.utils.path_validation import PathValidationError, _has_traversal_component

logger = get_logger(__name__)


def _expand(value: Any) -> Path:
    """Expand ``${VAR}`` and a leading ``~`` in a YAML path (unset vars stay literal)."""
    return Path(os.path.expandvars(str(value))).expanduser()


def resolve_output_dir(
    args: argparse.Namespace | Any,
    cfg_manager: ConfigManager | None,
) -> Path | None:
    """Resolve the effective output directory (CLI > YAML > ``None``).

    This is the **single source of truth** for output-directory resolution,
    shared by result saving (``commands._resolve_output_dir``) and plot
    writing (``plot_backend.resolve_plots_dir``) so the two cannot drift
    apart -- a normal run must not scatter JSON/NPZ results under the
    configured output tree while writing plots to the process cwd.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI namespace; ``args.output`` takes precedence when set.
    cfg_manager : ConfigManager or None
        Configuration manager, or ``None`` when no config is available.

    Returns
    -------
    pathlib.Path or None
        The resolved output directory, or ``None`` when no source resolves.

    Notes
    -----
    Resolution order:

    1. ``args.output`` (CLI override).
    2. ``output.directory`` (canonical template schema), optionally under
       ``output.base_directory``.
    3. ``output_settings.output_dir`` (legacy hand-written-config spelling).
    4. ``None`` (caller decides the fallback).
    """
    if getattr(args, "output", None) is not None:
        return Path(args.output)
    if cfg_manager is None:
        return None
    cfg = cfg_manager.config or {}

    # Preferred: output.directory (+ optional base_directory parent)
    output = cfg.get("output", {})
    if isinstance(output, dict):
        directory = output.get("directory")
        if directory:
            base = output.get("base_directory")
            if base:
                return _expand(base) / _expand(directory)
            return _expand(directory)

    # Legacy fallback: output_settings.output_dir
    settings = cfg.get("output_settings", {})
    if isinstance(settings, dict):
        raw = settings.get("output_dir")
        if raw:
            return _expand(raw)
    return None


def validate_output_dir(output_dir: Path | None) -> None:
    """Reject an unusable output directory WITHOUT creating it.

    Applies the same rules :func:`~xpcsjax.utils.path_validation.get_safe_output_dir`
    enforces after a run (no null bytes, no ``..`` component, not an existing
    non-directory), so a bad ``--output`` fails before the fit rather than
    after it. ``..`` is rejected, never normalized away.

    Raises
    ------
    PathValidationError
        If the path is unsafe or exists as a non-directory.
    """
    if output_dir is None:
        return
    shown = repr(str(output_dir))
    if "\x00" in str(output_dir):
        raise PathValidationError(f"Null bytes not allowed in path: {shown}")
    if _has_traversal_component(output_dir):
        raise PathValidationError(f"Path traversal detected in output directory: {shown}")
    # The nearest existing ancestor decides: a file anywhere on the path means mkdir fails
    # later (``Path.exists`` is False below a file, so the leaf alone is not enough).
    for candidate in (output_dir, *output_dir.parents):
        if os.path.lexists(candidate):
            if not candidate.is_dir():
                raise PathValidationError(
                    f"Output path exists but is not a directory: {str(candidate)!r}"
                )
            break


def load_and_merge_config(
    yaml_path: Path | str,
    cli_args: argparse.Namespace,
) -> ConfigManager:
    """Load a YAML config and apply CLI overrides.

    Parameters
    ----------
    yaml_path : pathlib.Path or str
        Path to the YAML config file.
    cli_args : argparse.Namespace
        Parsed CLI namespace whose ``initial_*`` / mode / output attributes
        may override YAML values.

    Returns
    -------
    ConfigManager
        Configuration manager holding the merged effective config.
    """
    logger.info("Loading configuration from %s", yaml_path)
    # Pre-validate YAML syntax so that a malformed file raises with the path
    # named rather than silently falling back to ConfigManager defaults.
    _yaml_path = Path(yaml_path)
    if _yaml_path.suffix.lower() in (".yaml", ".yml"):
        try:
            with _yaml_path.open(encoding="utf-8") as _f:
                _parsed = _yaml.safe_load(_f)
        except Exception as e:
            raise ValueError(f"Failed to load config from {yaml_path}: {e}") from e
        if not isinstance(_parsed, dict):
            raise ValueError(
                f"Failed to load config from {yaml_path}: top level must be a YAML mapping, "
                f"got {'an empty file' if _parsed is None else type(_parsed).__name__}"
            )
    try:
        # Mode + output-directory overrides are owned by
        # xpcsjax.service.config.load_config -- the SAME function the GUI uses
        # -- so the CLI no longer carries its own copy of that logic (it used
        # to, and had silently drifted: e.g. tolerating a config-manager double
        # without ``_normalize_analysis_mode``, which the service version
        # deliberately does not).
        config_manager = _service_load_config(
            yaml_path,
            mode=getattr(cli_args, "mode", None),
            output_dir=getattr(cli_args, "output", None),
        )
    except Exception as e:
        raise ValueError(f"Failed to load config from {yaml_path}: {e}") from e
    apply_cli_overrides(config_manager, cli_args)
    return config_manager


def apply_cli_overrides(
    config_manager: ConfigManager,
    args: argparse.Namespace,
) -> None:
    """Apply CLI ``--initial-*`` parameter overrides.

    Precedence is CLI args > YAML > the fit's built-in starting values.

    Parameters
    ----------
    config_manager : ConfigManager
        Manager whose ``config`` dict is mutated in place.
    args : argparse.Namespace
        Parsed CLI namespace supplying the override values.

    Notes
    -----
    Mode and output-directory overrides are NOT handled here -- they are
    applied by :func:`xpcsjax.service.config.load_config` inside
    :func:`load_and_merge_config`, before this function ever runs. NLSQ
    runtime knobs (``--multistart`` / ``--max-iterations`` / ``--tolerance`` /
    verbosity) are also not handled here; they are owned by
    :func:`xpcsjax.service.fit.apply_overrides`, the single authority for the
    ``optimization.nlsq.*`` block.
    """
    _apply_parameter_overrides(config_manager, args)


# --- CLI flag attr -> canonical parameter name -----------------------
#
# Covers the union of all four modes. A flag is applied only when its name is
# a fitted parameter of the configuration; otherwise it is ignored with a
# warning rather than written into the void or onto a colliding name.
#
# Per-mode canonical names (parameter_registry._MODE_PARAMS):
#   static_*    : D0, alpha, D_offset
#   laminar_flow: D0, alpha, D_offset, gamma_dot_t0, beta,
#                 gamma_dot_t_offset, phi0
#   two_component (heterodyne): D0_ref, alpha_ref, D_offset_ref,
#                 D0_sample, alpha_sample, D_offset_sample, v0, v_beta,
#                 v_offset, f0..f3, phi0_het
# Only entries with a corresponding ``--initial-*`` flag in args_parser.py
# appear here. two_component's reference/sample transport params
# (D0_ref, D0_sample, ...) and phi0_het have no CLI flags by design —
# with 14 parameters the two_component initial guess is set via YAML.
# The flags below still cover 7 of two_component's params (v0, v_beta,
# v_offset, f0..f3) since those names overlap.
_CLI_PARAM_MAP: dict[str, str] = {
    # Transport (static_* and laminar_flow)
    "initial_D0": "D0",
    "initial_alpha": "alpha",
    "initial_D_offset": "D_offset",
    # Shear / velocity exponent (laminar_flow)
    "initial_gamma_dot_t0": "gamma_dot_t0",
    "initial_gamma_dot_t_offset": "gamma_dot_t_offset",
    "initial_beta": "beta",
    # Velocity (two_component)
    "initial_v_beta": "v_beta",
    "initial_v0": "v0",
    "initial_v_offset": "v_offset",
    # Angle (laminar_flow)
    "initial_phi0": "phi0",
    # Fraction Fourier amplitudes (two_component)
    "initial_f0": "f0",
    "initial_f1": "f1",
    "initial_f2": "f2",
    "initial_f3": "f3",
}


def _starts_without_overrides(config_manager: ConfigManager) -> dict[str, float]:
    """Return the start value the fit would use for each parameter."""
    mode = config_manager.analysis_mode
    if mode == "two_component":
        return dict(HeterodyneParameterSpace.from_config(config_manager.config or {}).values)

    from xpcsjax.optimization.nlsq.core import (
        _get_default_initial_params,
        _load_initial_params_from_config,
    )

    configured, _ = _load_initial_params_from_config(config_manager, mode)
    return configured or _get_default_initial_params(mode)


def _fitted_parameters(config_manager: ConfigManager) -> set[str]:
    """Return the names of the parameters the fit will optimize, spelled as the flags are."""
    config = config_manager.config or {}
    mode = config_manager.analysis_mode
    if mode == "two_component":
        space = HeterodyneParameterSpace.from_config(config)
        return {_REGISTRY_ALIAS.get(name, name) for name in space.varying_names}
    manager = ParameterManager(config, mode)
    bounds = manager.get_parameter_bounds(manager.get_optimizable_parameters())
    return {str(b["name"]) for b in bounds if b["min"] != b["max"]}


def _drop_values_read_later(config: dict[str, Any], names: set[str]) -> None:
    """Drop two_component ``value`` entries that would override the flat list."""
    entries = [
        (entry.get("name"), entry)
        for entry in (config.get("parameter_space") or {}).get("bounds") or []
        if isinstance(entry, dict)
    ]
    for group in (config.get("parameters") or {}).values():
        entries += (group or {}).items()
    for name, entry in entries:
        if isinstance(entry, dict) and _canonical(str(name)) in names:
            entry.pop("value", None)


def _apply_parameter_overrides(
    config_manager: ConfigManager,
    args: argparse.Namespace,
) -> None:
    """Write CLI ``--initial-*`` values into the canonical config block.

    Parameters
    ----------
    config_manager : ConfigManager
        Manager whose ``config`` dict is mutated in place.
    args : argparse.Namespace
        Parsed CLI namespace; ``--initial-*`` attributes (mapped through
        :data:`_CLI_PARAM_MAP`) supply the override values.

    Notes
    -----
    A flag for a parameter that is not fitted is ignored with a warning. Every
    name without a flag gets the value the fit would have started from without
    it. In the homodyne modes ``initial_parameters.parameter_names`` is also the
    fitted set when ``active_parameters`` is unset, so a list is shortened only
    when it has no values and names outside the mode.
    """
    config = config_manager.config
    if config is None:  # pragma: no cover
        return

    # Collect CLI overrides keyed by canonical parameter name.
    overrides: dict[str, float] = {}
    for attr_name, param_name in _CLI_PARAM_MAP.items():
        value = getattr(args, attr_name, None)
        if value is not None:
            overrides[param_name] = float(value)
    if not overrides:
        return

    # An explicit CLI --initial-* value that cannot be honoured must abort the
    # run, not silently fall back to the values the user was trying to override.
    try:
        active_names = list(config_manager.get_active_parameters())
        config_manager.get_initial_parameters()  # rejects a malformed block
        starts = _starts_without_overrides(config_manager)
        fitted = _fitted_parameters(config_manager)
    except Exception as e:
        raise ValueError(f"cannot apply --initial-* overrides: {e}") from e

    applied: dict[str, float] = {}
    for name, val in overrides.items():
        if name in fitted:
            applied[name] = val
        else:
            logger.warning(
                "CLI override for %s ignored: it is not fitted in this configuration", name
            )
    if not applied:
        return

    mode = config_manager.analysis_mode

    def key(name: str) -> str:
        # Only two_component reads v_beta/phi0_het as aliases of beta/phi0.
        if mode == "two_component":
            return _canonical(name)
        return PARAMETER_NAME_MAPPING.get(name, name)

    ip = config.get("initial_parameters") or {}
    names = list(ip.get("parameter_names") or active_names)
    # Values without names are ignored by the fit, so they are ignored here too.
    configured = ip.get("values") if ip.get("parameter_names") else None
    if configured is not None:
        starts.update({key(n): v for n, v in zip(names, configured, strict=True)})
    elif any(key(n) not in starts for n in names):
        names = list(active_names)  # the list belongs to another mode
    # A name listed only in active_parameters may be missing from the list.
    listed = {key(n) for n in names}
    names += [n for n in applied if key(n) not in listed]
    starts.update({key(n): v for n, v in applied.items()})

    if mode != "two_component" and (ip.get("parameter_names") is None or "values" not in ip):
        # The file gives no start, so the fit estimates scaling from the data: keep that.
        ip["_scaling_unset"] = True
    ip["parameter_names"] = names
    ip["values"] = [float(starts[key(n)]) for n in names]
    config["initial_parameters"] = ip
    if mode == "two_component":
        _drop_values_read_later(config, {key(n) for n in applied})

    for name, val in applied.items():
        logger.info("CLI override: initial %s = %.6g", name, val)


__all__ = [
    "load_and_merge_config",
    "apply_cli_overrides",
    "resolve_output_dir",
    "validate_output_dir",
]
