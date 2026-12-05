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

from xpcsjax.config.manager import ConfigManager
from xpcsjax.service.config import load_config as _service_load_config
from xpcsjax.utils.logging import get_logger
from xpcsjax.utils.path_validation import PathValidationError, _has_traversal_component

logger = get_logger(__name__)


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
                return Path(str(base)) / str(directory)
            return Path(str(directory))

    # Legacy fallback: output_settings.output_dir
    settings = cfg.get("output_settings", {})
    if isinstance(settings, dict):
        raw = settings.get("output_dir")
        if raw:
            return Path(str(raw))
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

    Precedence is CLI args > YAML > parameter-registry defaults.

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
# Covers the union of all four modes. Names are intersected against the
# active parameter set for the resolved mode before being written, so a
# flag that doesn't apply to the active mode is safely ignored rather
# than written into the void or onto a colliding name.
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
    ``ConfigManager.get_initial_parameters()`` reads from
    ``config["initial_parameters"]["values"]`` -- a list positionally aligned
    with ``config["initial_parameters"]["parameter_names"]``. (It does *not*
    read ``config["parameters"]["initial_values"]``; writing there silently
    discarded every override.)

    Strategy: resolve the active parameter order, materialize the current
    initial values (filling registry mid-point defaults for nulls), apply the
    CLI overrides whose canonical name is in the active set, then write the
    canonical ``parameter_names`` + ``values`` lists back. Overrides whose name
    is not in the active set for the resolved mode are ignored.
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

    # Resolve the active parameter order and current (resolved) values. An
    # explicit CLI --initial-* value that cannot be honoured must abort the
    # run, not silently fall back to the YAML/registry defaults the user was
    # trying to override.
    try:
        active_names = list(config_manager.get_active_parameters())
        current: dict[str, float] = dict(config_manager.get_initial_parameters())
    except Exception as e:
        raise ValueError(f"cannot apply --initial-* overrides: {e}") from e

    # get_initial_parameters() only back-fills registry midpoint defaults when
    # config["initial_parameters"]["values"] is entirely null; a partial,
    # explicit values list returns just that subset. Without back-filling
    # here, any active_names entry missing from `current` would silently drop
    # out of the rewritten initial_parameters block below instead of getting
    # a midpoint default -- losing previously-present parameters with no log.
    missing = [name for name in active_names if name not in current]
    if missing:
        midpoints = config_manager._calculate_midpoint_defaults()
        for name in missing:
            if name in midpoints:
                current[name] = midpoints[name]
        still_missing = [name for name in missing if name not in current]
        if still_missing:
            logger.warning(
                "initial_parameters.values is missing %s with no registry default "
                "available; these will be dropped from the rewritten config",
                still_missing,
            )

    applied: dict[str, float] = {}
    for name, val in overrides.items():
        if name in active_names:
            current[name] = val
            applied[name] = val
        else:
            logger.debug(
                "CLI override --initial %s not in the active set for this mode; ignored",
                name,
            )
    if not applied:
        logger.warning(
            "No CLI --initial-* overrides matched the active parameter set (%s); none applied",
            ", ".join(active_names),
        )
        return

    # Write the canonical initial_parameters block that
    # get_initial_parameters() reads back.
    values = [float(current[name]) for name in active_names if name in current]
    names_written = [name for name in active_names if name in current]
    ip = config.setdefault("initial_parameters", {})
    if not isinstance(ip, dict):  # pragma: no cover — defensive
        ip = {}
        config["initial_parameters"] = ip
    ip["parameter_names"] = names_written
    ip["values"] = values

    for name, val in applied.items():
        logger.info("CLI override: initial %s = %.6g", name, val)


__all__ = [
    "load_and_merge_config",
    "apply_cli_overrides",
    "resolve_output_dir",
    "validate_output_dir",
]
