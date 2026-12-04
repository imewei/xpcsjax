"""Top-level command dispatcher for the xpcsjax CLI.

There is exactly one fitting path (``run_nlsq``),
plus two standalone plot-only modes (``--plot-experimental-data`` and
``--plot-simulated-data``) that skip optimization entirely.

The dispatcher's contract:
    * Parse-time validation has already happened in ``main.py``.
    * This function returns an int exit code:
        - 0 on success / converged optimization
        - 2 on optimizer non-convergence (still writes outputs)
        - non-zero raised by callees on hard errors (propagates to main)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from xpcsjax.cli.config_handling import (
    load_and_merge_config,
    resolve_output_dir,
    validate_output_dir,
)
from xpcsjax.cli.data_pipeline import load_and_validate_data, resolve_phi_angles
from xpcsjax.cli.optimization_runner import run_nlsq
from xpcsjax.cli.plot_dispatch import dispatch_plots
from xpcsjax.cli.result_saving import merge_fitted_c2, save_results
from xpcsjax.utils.logging import configure_logging, get_logger, log_exception

if TYPE_CHECKING:
    from xpcsjax.config.manager import ConfigManager
    from xpcsjax.optimization.nlsq.results import OptimizationResult

logger = get_logger(__name__)


def dispatch_command(args: argparse.Namespace) -> int:
    """Run the command implied by ``args``.

    Loads and merges the config, reconfigures logging from the config's
    ``logging:`` section, then dispatches to either a standalone plot mode or
    the default NLSQ fit pipeline.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments (already validated in :mod:`xpcsjax.cli.main`).

    Returns
    -------
    int
        Exit code: 0 on success, 2 on optimizer non-convergence. Callee
        exceptions propagate to the caller.

    Notes
    -----
    Branches:

    - Standalone plot modes (``--plot-experimental-data`` /
      ``--plot-simulated-data``): skip optimization, render plots, return 0.
    - Default: load config + data, run NLSQ, save, then plot.
    """
    cfg_manager = load_and_merge_config(args.config, args)

    # Fail on an unusable output directory (e.g. a ``..`` traversal) before any
    # logging file / data load / fit, not after an expensive run has finished.
    validate_output_dir(resolve_output_dir(args, cfg_manager))

    # The bootstrap configure_logging() in main() runs before the config file
    # is parsed, so the config's `logging:` section — including file output —
    # is only applied here, once cfg_manager exists.
    configure_logging(
        logging_config=(cfg_manager.config or {}).get("logging"),
        verbose=bool(getattr(args, "verbose", False)),
        quiet=bool(getattr(args, "quiet", False)),
        output_dir=resolve_output_dir(args, cfg_manager),
    )

    standalone_plot = bool(
        getattr(args, "plot_experimental_data", False)
        or getattr(args, "plot_simulated_data", False)
    )

    if standalone_plot:
        return _dispatch_standalone_plot(args, cfg_manager)

    return _dispatch_fit(args, cfg_manager)


# ---------------------------------------------------------------------------
# Standalone plot modes (skip optimization)
# ---------------------------------------------------------------------------


def _dispatch_standalone_plot(
    args: argparse.Namespace,
    cfg_manager: ConfigManager,
) -> int:
    """Plot experimental data and/or simulated C2 heatmaps without optimizing.

    Both flags are unrelated to each other (non-exclusive) — mirrors
    plot_dispatch.dispatch_plots, which runs `if plot_exp:` and `if plot_sim:`
    as separate blocks.
    """
    data = None
    if getattr(args, "plot_experimental_data", False):
        logger.info("Standalone mode: plot experimental data for QC")
        data = load_and_validate_data(args, cfg_manager)

    if getattr(args, "plot_simulated_data", False):
        logger.info("Standalone mode: plot simulated C2 heatmaps from config parameters")
        # Simulated mode doesn't need experimental data on disk

    return dispatch_plots(args, cfg_manager, data=data, result=None)


# ---------------------------------------------------------------------------
# Default: NLSQ fit pipeline
# ---------------------------------------------------------------------------


def _dispatch_fit(
    args: argparse.Namespace,
    cfg_manager: ConfigManager,
) -> int:
    """Load data → run NLSQ → save → plot. Returns 0 / 2."""
    # Load + filter experimental data. Exceptions propagate un-logged: the
    # single log_exception call in main.py is the one place a fit-pipeline
    # failure gets reported, tagged with the phase that raised it (see the
    # ``xpcsjax_phase`` attribute set below) rather than being logged three
    # times on the way up (audit C18).
    try:
        data = load_and_validate_data(args, cfg_manager)
    except Exception as exc:
        exc.xpcsjax_phase = "load_data"  # type: ignore[attr-defined]
        raise

    try:
        phi_angles = resolve_phi_angles(args, cfg_manager)
    except ValueError as exc:
        # This is purely an informational log below (the actual fit does not
        # consume phi_angles from this call) — a malformed --phi-angles value
        # already produces a non-fatal validate_args() warning, so mirror that
        # non-fatal handling here instead of aborting the whole run just to
        # skip printing one log line.
        logger.warning("Could not resolve phi angles for logging: %s", exc)
        phi_angles = None
    if phi_angles is not None:
        logger.info("Analyzing %d phi angle(s): %s", len(phi_angles), phi_angles)

    # Run NLSQ
    try:
        result: OptimizationResult = run_nlsq(args, cfg_manager, data)
    except Exception as exc:
        exc.xpcsjax_phase = "run_nlsq"  # type: ignore[attr-defined]
        raise

    # Persist results
    output_dir = _resolve_output_dir(args, cfg_manager)
    if output_dir is not None:
        try:
            save_results(
                result,
                output_dir=output_dir,
                output_format=args.output_format,
                config_manager=cfg_manager,
                args=args,
                phi_angles=data.get("phi_angles_list") if isinstance(data, dict) else None,
            )
        except Exception as exc:
            exc.xpcsjax_phase = "save_results"  # type: ignore[attr-defined]
            raise
    else:
        logger.warning(
            "No output directory resolved (pass --output or set "
            "output.directory in the config) - fit results were NOT saved to disk."
        )

    # Plotting
    plot_enabled = bool(getattr(args, "plot", True))
    if plot_enabled or getattr(args, "save_plots", False):
        try:
            dispatch_plots(args, cfg_manager, data=data, result=result)
        except Exception as exc:
            # Don't fail the whole run on plotting errors — log and continue
            log_exception(logger, exc, context={"command": "dispatch_plots"})

        # The default post-fit plot set includes the "simulated" family, which
        # computes and writes c2_exp/c2_fitted/residuals to
        # <plots_dir>/simulated_data/c2_fitted_data.npz -- but nlsq_result.npz
        # itself never gets them. Merge them in too, best-effort, so the
        # primary result artifact carries the data users actually need for
        # downstream re-analysis without digging into the plots directory.
        # Only when this run wrote an NPZ (json-only saves leave none, and a
        # stale NPZ from an earlier run must not be merged into). The plots dir
        # is output_dir/"plots" (what resolve_plots_dir resolves) without the
        # mkdir, which would raise outside the try if "plots" is a file.
        if output_dir is not None and str(args.output_format).lower().strip() in (
            "npz",
            "both",
        ):
            merge_fitted_c2(
                output_dir / "nlsq_result.npz",
                output_dir / "plots" / "simulated_data" / "c2_fitted_data.npz",
            )

    # Exit code: 0 on convergence, 2 otherwise
    success = bool(getattr(result, "success", False))
    if not success:
        logger.warning(
            "NLSQ optimizer did NOT converge — outputs were written but the "
            "fit is not trustworthy. Review nlsq_diagnostics in the result."
        )
        return 2
    return 0


def _resolve_output_dir(
    args: argparse.Namespace,
    cfg_manager: ConfigManager,
) -> Path | None:
    """Resolve the effective output directory (CLI > YAML > None).

    Thin wrapper over :func:`config_handling.resolve_output_dir`, the single
    source of truth shared with the plot path so result and plot artifacts
    always land under the same configured root.
    """
    return resolve_output_dir(args, cfg_manager)


__all__ = ["dispatch_command"]
