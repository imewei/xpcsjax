"""Headless NLSQ fit service — the argparse-free core of the CLI fit path.

Worker-side module: it imports JAX (via :func:`xpcsjax.fit_nlsq`) and must only
be imported by the fit worker, never by the GUI process. Do NOT re-export it
from ``xpcsjax.service.__init__`` (that would defeat the JAX-free import guard
on ``xpcsjax.service.events``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from xpcsjax import OptimizationResult, fit_nlsq
from xpcsjax.service.events import FitEvent, Iteration, Started
from xpcsjax.utils.logging import get_logger

if TYPE_CHECKING:
    from xpcsjax.config.manager import ConfigManager

logger = get_logger(__name__)

_NLSQ_SECTION = ("optimization", "nlsq")


def _set_nested(cfg: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    """Set ``cfg[path[0]][path[1]]...`` = value, creating dicts as needed.

    Parameters
    ----------
    cfg : dict[str, Any]
        The top-level config dict to mutate.
    path : tuple[str, ...]
        Sequence of keys describing the nested path.
    value : Any
        The value to store at the leaf key.
    """
    node = cfg
    for key in path[:-1]:
        existing = node.get(key)
        if not isinstance(existing, dict):
            if existing is not None:
                logger.warning(
                    "Config key %r was %r (not a dict); overwriting with a "
                    "nested dict to apply the '%s' override.",
                    key,
                    existing,
                    ".".join(path),
                )
            existing = {}
            node[key] = existing
        node = existing
    node[path[-1]] = value


@dataclass(frozen=True)
class FitOverrides:
    """Typed, argparse-free form of the CLI's NLSQ runtime knobs.

    Attributes
    ----------
    multistart : bool or None
        Enable or disable multi-start NLSQ. ``None`` leaves the config
        key untouched.
    multistart_n : int or None
        Number of random starts. ``None`` leaves the config key untouched.
    max_iterations : int or None
        Maximum solver evaluations/iterations applied to
        ``optimization.nlsq.max_iterations``, ``optimization.nlsq.max_nfev``
        (read by ``two_component``), and ``optimization.max_iterations`` (read
        by out-of-core). ``None`` leaves all three config keys untouched.
    tolerance : float or None
        Convergence tolerance applied to ``ftol``, ``xtol``, ``gtol``, and
        ``tolerance`` (read by the sequential route) under
        ``optimization.nlsq``. ``None`` leaves all four config keys untouched.
    verbose : bool
        When ``True`` (and ``quiet`` is ``False``), sets ``nlsq.verbose=2``.
    quiet : bool
        When ``True``, sets ``nlsq.verbose=0`` (wins over ``verbose``).
    """

    multistart: bool | None = None
    multistart_n: int | None = None
    max_iterations: int | None = None
    tolerance: float | None = None
    verbose: bool = False
    quiet: bool = False


def apply_overrides(config_manager: ConfigManager, overrides: FitOverrides) -> None:
    """Merge ``overrides`` into ``config_manager.config`` in place.

    Behaviour-identical to the legacy
    ``cli.optimization_runner.apply_cli_overrides``; only the input shape
    changed (typed dataclass instead of ``argparse.Namespace``).

    Parameters
    ----------
    config_manager : ConfigManager
        The config manager whose ``.config`` dict is mutated. If
        ``.config`` is not a :class:`dict`, this function is a no-op.
    overrides : FitOverrides
        Typed overrides to apply. Fields that are ``None`` (or ``False``
        for the bool verbosity flags) are silently skipped.
    """
    cfg = config_manager.config
    if not isinstance(cfg, dict):
        logger.warning(
            "config_manager.config is not a dict (%s); CLI overrides skipped.",
            type(cfg).__name__,
        )
        return

    if overrides.multistart is not None:
        _set_nested(cfg, (*_NLSQ_SECTION, "multi_start", "enable"), bool(overrides.multistart))
        logger.info("Override: multi_start.enable = %s", bool(overrides.multistart))

    if overrides.multistart_n is not None:
        _set_nested(cfg, (*_NLSQ_SECTION, "multi_start", "n_starts"), int(overrides.multistart_n))
        logger.info("Override: multi_start.n_starts = %d", int(overrides.multistart_n))

    if overrides.max_iterations is not None:
        max_iter = int(overrides.max_iterations)
        _set_nested(cfg, (*_NLSQ_SECTION, "max_iterations"), max_iter)
        # Heterodyne routes read nlsq.max_nfev; out-of-core reads optimization.max_iterations.
        _set_nested(cfg, (*_NLSQ_SECTION, "max_nfev"), max_iter)
        _set_nested(cfg, ("optimization", "max_iterations"), max_iter)
        logger.info(
            "Override: nlsq.max_iterations = nlsq.max_nfev = optimization.max_iterations = %d",
            max_iter,
        )

    if overrides.tolerance is not None:
        ftol = float(overrides.tolerance)
        _set_nested(cfg, (*_NLSQ_SECTION, "ftol"), ftol)
        _set_nested(cfg, (*_NLSQ_SECTION, "xtol"), ftol)
        # Relax gtol too: on degenerate fits trf often stops on gtol before
        # ftol/xtol, so omitting it makes --tolerance a partial no-op there.
        _set_nested(cfg, (*_NLSQ_SECTION, "gtol"), ftol)
        # The sequential per-angle route reads nlsq.tolerance instead of ftol.
        _set_nested(cfg, (*_NLSQ_SECTION, "tolerance"), ftol)
        logger.info("Override: nlsq.ftol = nlsq.xtol = nlsq.gtol = nlsq.tolerance = %g", ftol)

    if overrides.verbose or overrides.quiet:
        # 0 = silent, 1 = default, 2 = chatty; quiet wins.
        v = 0 if overrides.quiet else (2 if overrides.verbose else 1)
        # The flat key is what the heterodyne parser reads; the homodyne parser reads
        # ``progress.verbose`` / ``progress.enable``, so quiet must reach both.
        _set_nested(cfg, (*_NLSQ_SECTION, "verbose"), v)
        _set_nested(cfg, (*_NLSQ_SECTION, "progress", "verbose"), v)
        if v == 0:
            _set_nested(cfg, (*_NLSQ_SECTION, "progress", "enable"), False)


def run_fit(
    config_manager: ConfigManager,
    data: dict[str, Any],
    *,
    overrides: FitOverrides | None = None,
    run_id: str = "",
    on_event: Callable[[FitEvent], None] | None = None,
) -> OptimizationResult:
    """Run an NLSQ fit and return the aggregate result.

    Argparse-free core of ``cli.optimization_runner.run_nlsq``. Applies typed
    ``overrides`` to the config, dispatches through :func:`xpcsjax.fit_nlsq`
    (which routes ``two_component`` to the heterodyne multi-phi path and all
    other modes to ``fit_nlsq_jax``), and normalizes the return to an
    :class:`OptimizationResult`. CLI-flavored side effects (bound-saturation
    warnings, summary logging, the homodyne JSON trio) live in the CLI adapter,
    not here.

    Parameters
    ----------
    config_manager : ConfigManager
        Already-merged config; mode is set. Mutated in place by ``overrides``.
    data : dict
        XPCS data dict accepted by :func:`xpcsjax.fit_nlsq`.
    overrides : FitOverrides, optional
        Typed NLSQ runtime knobs. ``None`` applies nothing.
    run_id : str, optional
        Identifier stamped onto emitted events.
    on_event : callable, optional
        Sink for :class:`~xpcsjax.service.events.FitEvent` objects. ``None``
        (the CLI default) emits nothing and reproduces legacy behavior exactly.

    Returns
    -------
    OptimizationResult
        The aggregate fit result.
    """
    apply_overrides(config_manager, overrides or FitOverrides())

    mode = ""
    if isinstance(getattr(config_manager, "config", None), dict):
        mode = str(config_manager.config.get("analysis_mode", ""))

    if on_event is not None:
        on_event(Started(run_id=run_id, seq=0, mode=mode, settings_summary=repr(overrides)))

    on_iteration = None
    if on_event is not None:

        def on_iteration(n: int, ssr: float) -> None:
            on_event(Iteration(run_id=run_id, seq=0, n=int(n), ssr=float(ssr), chi2=float(ssr)))

    # Only pass on_iteration when we actually have one, preserving the legacy
    # 2-positional-arg call shape ``fit_nlsq(data, config_manager)`` on the
    # default (no-observer) path — so pre-existing callers and Plan-1B stubs
    # (``lambda data, cm: ...``) keep working unchanged (no cross-plan edits).
    fit_kwargs = {} if on_iteration is None else {"on_iteration": on_iteration}
    result = fit_nlsq(data, config_manager, **fit_kwargs)

    if not isinstance(result, OptimizationResult):
        # MultiStartResult and similar wrappers expose ``.best``.
        best = getattr(result, "best", None)
        if isinstance(best, OptimizationResult):
            result = best
        else:
            raise TypeError(
                f"fit_nlsq returned unexpected type {type(result).__name__}; "
                "expected OptimizationResult"
            )

    # Mode-agnostic, scale-free goodness-of-fit (advisory; never raises).
    from xpcsjax.service.fit_quality import attach_fit_quality

    attach_fit_quality(result, data, config_manager)

    return result
