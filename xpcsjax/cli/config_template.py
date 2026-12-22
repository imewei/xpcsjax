"""YAML template logic for xpcsjax configuration generation.

Provides the mode-to-template map, template path resolution, config generation
from templates, template display, config validation, the interactive prompt
helper, and the interactive config builder.

This module is imported by :mod:`xpcsjax.cli.config_generator`, which re-exports
the public symbols as a facade so existing callers are unaffected.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import Any

from xpcsjax.config.instrument_settings import instrument_problems
from xpcsjax.config.manager import ConfigManager
from xpcsjax.io.json_utils import atomic_write_text
from xpcsjax.service.config import ValidationReport, available_modes
from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# Mode → template-filename map. Modes are single-sourced from
# xpcsjax.service.config.available_modes() (xpcsjax.config.types.AnalysisMode)
# rather than a second hardcoded literal; the filename follows every shipped
# template's ``xpcsjax_<mode>.yaml`` naming convention under
# ``xpcsjax/config/templates/``.
# -----------------------------------------------------------------------------
_VALID_MODES: tuple[str, ...] = tuple(available_modes())
_MODE_TO_TEMPLATE: dict[str, str] = {mode: f"xpcsjax_{mode}.yaml" for mode in _VALID_MODES}


def get_template_path(mode: str) -> Path:
    """Return the filesystem path to the YAML template for *mode*.

    Parameters
    ----------
    mode : str
        One of ``static_anisotropic``, ``static_isotropic``,
        ``laminar_flow``, or ``two_component``.

    Returns
    -------
    pathlib.Path
        Path to the mode-specific template YAML file shipped under
        ``xpcsjax/config/templates/``.

    Raises
    ------
    ValueError
        If *mode* is not one of the four supported modes.
    FileNotFoundError
        If the template file is missing from the installed package.
    """
    if mode not in _MODE_TO_TEMPLATE:
        raise ValueError(f"Invalid mode '{mode}'. Must be one of: {', '.join(_VALID_MODES)}")

    filename = _MODE_TO_TEMPLATE[mode]
    # importlib.resources.files returns a Traversable; cast through Path for
    # downstream filesystem ops. Templates ship as real files inside the
    # installed package (no zip-import quirks expected for xpcsjax).
    template_path = Path(str(files("xpcsjax.config") / "templates" / filename))

    if not template_path.exists():
        raise FileNotFoundError(f"Template not found for mode '{mode}': {template_path}")

    return template_path


def generate_config(
    mode: str,
    output_path: Path | str,
    overwrite: bool = False,
    data_path: str | None = None,
    q: float | None = None,
    dt: float | None = None,
    time_length: int | None = None,
    start_frame: int | None = None,
    frame_step: int | None = None,
    time_unit: str | None = None,
    gap: float | None = None,
) -> Path:
    """Generate a populated configuration file from a mode-specific template.

    Copies the template for *mode* and applies string-level substitutions for
    any provided data path / scattering / timing values, then writes the
    result to *output_path*.

    Parameters
    ----------
    mode : str
        Analysis mode -- one of ``static_anisotropic``, ``static_isotropic``,
        ``laminar_flow``, or ``two_component``.
    output_path : pathlib.Path or str
        Destination YAML path.
    overwrite : bool, optional
        If ``True``, replace an existing file at *output_path*.
    data_path : str or None, optional
        If provided, injected as the ``file_path`` entry.
    q : float or None, optional
        If provided, injected as ``scattering.wavevector_q``.
    dt : float or None, optional
        If provided, injected as ``analyzer_parameters.dt``.
    time_length : int or None, optional
        If provided, injected as ``end_frame`` (last frame, inclusive).
    start_frame, frame_step, time_unit : optional
        If provided, injected as ``analyzer_parameters.<name>``.
    gap : float or None, optional
        If provided, injected as ``geometry.stator_rotor_gap``; ignored (with a
        warning) for modes other than ``laminar_flow``.

    Returns
    -------
    pathlib.Path
        Path to the generated config file.

    Raises
    ------
    ValueError
        For an unknown *mode*.
    FileExistsError
        If *output_path* exists and *overwrite* is ``False``.

    Notes
    -----
    Substitution is by exact placeholder match against the canonical template
    values; a missing placeholder is warned about (not raised) and skipped.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"Invalid mode '{mode}'. Must be one of: {', '.join(_VALID_MODES)}")

    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"File exists: {output_path}. Use --overwrite to replace.")

    template_path = get_template_path(mode)
    with open(template_path, encoding="utf-8") as f:
        content = f.read()

    # Every instrument setting ships blank (``key: null``) in the templates; a
    # provided value fills its line, an unprovided one stays blank (a draft).
    import re

    import yaml

    def _scalar(value: object) -> str:
        # yaml.dump appends a "\n...\n" document-end marker to a bare scalar;
        # taking the first non-empty line yields just the serialized scalar
        # (quoted/escaped as needed) without splicing the "..." marker into the
        # template mid-line (audit C2). `width` must be effectively unbounded or
        # the emitter folds long space-containing scalars (e.g. a path with
        # spaces) onto continuation lines that the [0] slice would silently drop.
        if isinstance(value, str) and "\n" in value:
            # Force the double-quoted style: it escapes the newline (and any
            # control / non-BMP character) so the scalar stays on one line.
            return yaml.dump(value, default_style='"', width=1 << 31).strip()
        return yaml.dump(value, default_flow_style=True, width=1 << 31).splitlines()[0].strip()

    def _fill(text: str, key: str, value: object) -> str:
        pattern = re.compile(rf"(?m)^(\s*){re.escape(key)}:([ \t]*)null\b")
        if not pattern.search(text):
            logger.warning("Blank '%s' not found in template for mode '%s'", key, mode)
            return text
        return pattern.sub(lambda m: f"{m.group(1)}{key}: {_scalar(value)}", text, count=1)

    if data_path is not None:
        content = _fill(content, "file_path", data_path)
    if gap is not None and mode != "laminar_flow":
        logger.warning("stator_rotor_gap is a laminar_flow setting; ignored for mode '%s'", mode)
        gap = None
    for key, value in (
        ("wavevector_q", q),
        ("dt", dt),
        ("end_frame", time_length),
        ("start_frame", start_frame),
        ("frame_step", frame_step),
        ("time_unit", time_unit),
        ("stator_rotor_gap", gap),
    ):
        if value is not None:
            content = _fill(content, key, value)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # A failed write must not damage an existing file, and without ``overwrite`` a file another
    # process created after the check above is never replaced (FileExistsError).
    atomic_write_text(output_path, content, overwrite=overwrite)

    logger.info("Generated xpcsjax configuration: %s (mode=%s)", output_path, mode)
    return output_path


def show_template(mode: str) -> None:
    """Print the contents of the template for *mode* to stdout.

    Parameters
    ----------
    mode : str
        One of the four supported analysis modes.

    Raises
    ------
    ValueError
        If *mode* is not supported.
    FileNotFoundError
        If the template file is missing from the package.
    """
    template_path = get_template_path(mode)
    with open(template_path, encoding="utf-8") as f:
        sys.stdout.write(f.read())


def validate_config_file(config_path: Path | str) -> ValidationReport:
    """Validate an existing YAML configuration file.

    Parses the YAML and attempts to construct a
    :class:`~xpcsjax.config.manager.ConfigManager` against it. This is a
    pure library function -- it neither logs nor prints; the caller (the
    ``xpcsjax-config --validate`` command, see ``config_generator.main``)
    is responsible for reporting the result to the user.

    Note this validates a config *file on disk* (YAML syntax + ConfigManager
    construction); it is distinct from
    :func:`xpcsjax.service.config.validate_config`, which validates an
    already-parsed config *dict* against the parameter registry.

    Parameters
    ----------
    config_path : pathlib.Path or str
        Path to a YAML configuration file.

    Returns
    -------
    ValidationReport
        ``ok=True`` if the file exists, parses as YAML, constructs a valid
        ``ConfigManager`` and its instrument settings are valid; blank or
        absent settings do not fail it but are listed in ``incomplete``
        (``status == "incomplete"``). Otherwise ``ok=False`` with the failure
        reason in ``errors``.
    """
    config_path = Path(config_path)

    if not config_path.exists():
        return ValidationReport(ok=False, errors=[f"File not found: {config_path}"])

    # Parse YAML first to give a clean error for syntactic issues before
    # ConfigManager's heavier structural checks run.
    import yaml

    try:
        with open(config_path, encoding="utf-8") as f:
            parsed = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        return ValidationReport(ok=False, errors=[f"Failed to parse YAML: {exc}"])
    except (OSError, UnicodeError) as exc:  # UnicodeError: e.g. a UTF-16 file
        return ValidationReport(ok=False, errors=[f"Failed to read file: {exc}"])

    if not isinstance(parsed, dict):
        return ValidationReport(
            ok=False,
            errors=[
                "Config must be a YAML mapping, got "
                f"{'an empty file' if parsed is None else type(parsed).__name__}"
            ],
        )

    try:
        ConfigManager(str(config_path))
    except Exception as exc:
        return ValidationReport(ok=False, errors=[f"Structural validation failed: {exc}"])

    # Instrument settings: blank/absent = incomplete draft (ok, reported); invalid
    # or in an old key location = error. XPCSJAX_VALIDATE_CONFIG does not skip this.
    missing, invalid, structural = instrument_problems(parsed)
    errors = [*invalid, *structural]
    return ValidationReport(ok=not errors, errors=errors, incomplete=list(missing))


# -----------------------------------------------------------------------------
# Interactive builder (lightweight). Returns a config dict — the caller is
# responsible for serializing it. Kept simple; for production runs users
# should edit a generated template directly.
# -----------------------------------------------------------------------------
def _positive_float(raw: str) -> float:
    """Parse a finite float strictly greater than 0 (``ValueError`` otherwise)."""
    number = float(raw)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"expected a positive finite number, got {raw!r}")
    return number


def _prompt(
    label: str,
    default: str,
    *,
    required: bool = False,
    cast: Callable[[str], Any] | None = None,
) -> Any:
    """Prompt the user for a value, looping until a valid answer is given.

    Parameters
    ----------
    label : str
        Display label shown before the input.
    default : str
        Default value used when the answer is empty (and not required); shown
        in brackets.
    required : bool, optional
        If ``True``, an empty answer is rejected and re-prompted.
    cast : type or None, optional
        If given, the response is cast to this type; a failed cast re-prompts.

    Returns
    -------
    Any
        The user-supplied (or default) value, cast to *cast* when provided.
    """
    while True:
        suffix = f" [{default}]" if default and not required else ""
        raw = input(f"{label}{suffix}: ").strip()

        if not raw:
            if required:
                print("  This field is required.")
                continue
            raw = default

        if cast is not None:
            try:
                return cast(raw)
            except (ValueError, TypeError):
                print(f"  Invalid value. Expected {cast.__name__}.")
                continue

        return raw


def interactive_builder(mode: str) -> dict[str, Any]:
    """Build a minimal configuration dict via interactive prompts.

    Parameters
    ----------
    mode : str
        Target analysis mode, recorded under ``analysis_mode``.

    Returns
    -------
    dict
        Configuration dictionary suitable for :func:`yaml.safe_dump`.

    Raises
    ------
    ValueError
        If *mode* is not one of the four supported modes.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"Invalid mode '{mode}'. Must be one of: {', '.join(_VALID_MODES)}")

    print(f"=== xpcsjax Config Builder (mode={mode}) ===\n")

    # No defaults: every instrument setting is asked for and must be answered.
    data_path = _prompt("Data file path", "", required=True)
    q = _prompt("Wavevector q [Å⁻¹]", "", required=True, cast=_positive_float)
    dt = _prompt("Time step dt [seconds]", "", required=True, cast=_positive_float)

    def _start_frame(raw: str) -> int:
        value = int(raw)
        if value < 1:
            raise ValueError("start frame must be >= 1")
        return value

    start_frame = _prompt("Starting frame (1-indexed)", "", required=True, cast=_start_frame)

    def _end_frame(raw: str) -> int:
        value = int(raw)
        if value <= start_frame:
            raise ValueError("end frame must be greater than the starting frame")
        return value

    end_frame = _prompt(
        "Ending frame (inclusive; -1 is not accepted)", "", required=True, cast=_end_frame
    )

    def _frame_step(raw: str) -> int:
        if int(raw) != 1:
            raise ValueError("frame step must be 1")
        return 1

    frame_step = _prompt("Frame step (must be 1)", "", required=True, cast=_frame_step)

    def _time_unit(raw: str) -> str:
        if raw != "seconds":
            raise ValueError('time unit must be "seconds"')
        return raw

    time_unit = _prompt('Time unit (must be "seconds")', "", required=True, cast=_time_unit)
    gap = (
        _prompt("Stator-rotor gap [Å]", "", required=True, cast=_positive_float)
        if mode == "laminar_flow"
        else None
    )

    def _phi_angles(raw: str) -> list[float]:
        angles = [float(p.strip()) for p in raw.split(",") if p.strip()]
        if not all(math.isfinite(a) for a in angles):
            raise ValueError("phi angles must be finite")
        return angles

    phi_angles = _prompt("Phi angles (comma-separated, degrees)", "0.0", cast=_phi_angles)

    output_dir = _prompt("Output directory", "./output")

    scattering: dict[str, Any] = {"wavevector_q": q}
    if phi_angles:
        scattering["phi_angles"] = phi_angles

    config: dict[str, Any] = {
        "metadata": {
            "config_version": "0.1.10",
            "description": f"xpcsjax {mode} — interactive build",
        },
        "analysis_mode": mode,
        "analyzer_parameters": {
            "dt": dt,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "frame_step": frame_step,
            "time_unit": time_unit,
            "scattering": scattering,
        },
        "experimental_data": {
            "file_path": data_path,
        },
        "optimization": {
            "method": "nlsq",
        },
        "output": {
            # Canonical key per the shipped templates is ``directory``
            # (read by the CLI's output resolver), not ``output_dir``.
            "directory": output_dir,
        },
    }

    if gap is not None:
        config["analyzer_parameters"]["geometry"] = {"stator_rotor_gap": gap}

    logger.info("Interactive config built (mode=%s)", mode)
    print("\nConfiguration built successfully.")
    return config
