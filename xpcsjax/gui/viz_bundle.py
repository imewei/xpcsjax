"""Load the JAX-free interactive-plot data bundle from the fit's own artifact."""

from __future__ import annotations

import json
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.lib.npyio import NpzFile

logger = logging.getLogger(__name__)


@dataclass
class VizBundle:
    """Arrays needed for in-app interactive plots (numpy; no JAX)."""

    exp_c2: np.ndarray
    model_c2: np.ndarray | None = None
    residuals: np.ndarray | None = None
    t1: np.ndarray | None = None
    t2: np.ndarray | None = None
    phi_angles: np.ndarray | None = None


# The fit already writes every field we need (generate_nlsq_plots,
# nlsq_plots.py:1155-1162) — no separate viz_data.npz is produced.
_FITTED = ("plots", "simulated_data", "c2_fitted_data.npz")
_FITTED_CONFIG = "simulation_config_fitted.json"  # written next to the NPZ

# Every fit path of these modes drops all (t1, t2) pairs touching frame 0, so the model value
# there is a placeholder, not a fit result (xpcsjax.viz.nlsq_plots._blank_frame0, which this
# JAX-free module cannot import).
_FRAME0_EXCLUDED_MODES = frozenset({"two_component"})


def _saved_analysis_mode(fitted_path: Path) -> str | None:
    """Return ``physics.analysis_mode`` from the JSON beside the NPZ, or ``None`` if unreadable."""
    try:
        mode = json.loads(fitted_path.with_name(_FITTED_CONFIG).read_text())["physics"][
            "analysis_mode"
        ]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return mode if isinstance(mode, str) else None


def _get(npz: NpzFile, key: str) -> np.ndarray | None:
    return np.asarray(npz[key]) if key in npz.files else None


def _numeric_axis(values: np.ndarray | None, name: str = "array") -> np.ndarray | None:
    """Drop an optional array that is not real-numeric (axes, model, residuals)."""
    if values is None:
        return None
    if values.dtype.kind not in "iuf":
        logger.warning(
            "Ignoring %r in the plot bundle: dtype %s is not real-numeric", name, values.dtype
        )
        return None
    return values


def load_viz_bundle(result_dir: str | Path) -> VizBundle | None:
    """Load the interactive-plot bundle from ``<result_dir>/plots/simulated_data/c2_fitted_data.npz``.

    Returns ``None`` if that artifact is absent/unreadable (including a truncated archive) or has
    no real-numeric ``c2_exp``.
    ``residuals`` is read directly when the fit already stored it
    (``nlsq_plots.py:1158``); if a model surface is present but residuals
    weren't stored, they're recomputed here as plain ``exp - model`` numpy
    arithmetic (never via JAX -- this module stays JAX-free). Both
    ``model_c2``/``residuals`` are left ``None`` when the fitted surface is
    absent (exp-only views).
    """
    fitted_path = Path(result_dir).joinpath(*_FITTED)
    if not fitted_path.is_file():
        return None
    try:
        with np.load(fitted_path) as npz:
            exp = _numeric_axis(_get(npz, "c2_exp"), "c2_exp")
            if exp is None:  # absent or not readable as numbers: nothing to show
                return None
            # A text/complex model or residual array is treated as absent: exp-only views, or
            # the residuals are recomputed from a valid model below.
            model = _numeric_axis(_get(npz, "c2_fitted"), "c2_fitted")
            residuals = _numeric_axis(_get(npz, "residuals"), "residuals")
            t1, t2, phi = (_numeric_axis(_get(npz, key), key) for key in ("t1", "t2", "phi_angles"))
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return None  # unreadable or truncated archive: treated as a missing bundle

    if model is not None and model.shape != exp.shape:
        model, residuals = None, None
    if residuals is not None and residuals.shape != exp.shape:
        residuals = None  # a malformed residual array is treated as absent and recomputed below
    if model is None:
        residuals = None  # no model surface -> exp-only views
    elif residuals is None:
        residuals = exp - model  # fall back to the viz convention if not stored

    if residuals is not None and _saved_analysis_mode(fitted_path) in _FRAME0_EXCLUDED_MODES:
        # Also covers artifacts written before the fit masked frame 0 itself (idempotent).
        residuals = residuals.astype(float, copy=True)
        residuals[..., 0, :] = np.nan
        residuals[..., :, 0] = np.nan

    return VizBundle(exp_c2=exp, model_c2=model, residuals=residuals, t1=t1, t2=t2, phi_angles=phi)
