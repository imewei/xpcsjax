"""A4: the out-of-core route is one shared function so the initial-decision
and strategy-recheck call sites in ``NLSQWrapper.fit`` can never drift again.

Before this fix, the initial trigger resolved ``per_angle_mode`` with the
plain (non-pinned) resolver while the recheck trigger used
``resolve_per_angle_mode_static_pinned``, so the same fit got different
``reduced_chi_squared`` depending on which trigger fired. The route now takes
its degrees of freedom from the solver's ``n_params_effective`` (falling back
to the length of the fitted vector), so no per-angle-mode token can change it.
"""

from __future__ import annotations

import numpy as np
import pytest

from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.nlsq.wrapper_out_of_core_route import run_out_of_core_route


class _NullLogger:
    def info(self, *a, **k):
        pass

    warning = critical = error = info


class _FakeConfig:
    def __init__(self, anti_degeneracy: dict) -> None:
        self.config = {"optimization": {"nlsq": {"anti_degeneracy": anti_degeneracy}}}


def _canned_ooc(*, initial_params, **_kwargs):
    n = len(initial_params)
    return (
        np.asarray(initial_params, dtype=float),
        np.eye(n),
        {"chi_squared": 130.0, "convergence_status": "converged", "iterations": 5},
    )


def _canned_ooc_counting(n_effective: int):
    """A solver double that reports its own effective parameter count."""

    def fit(*, initial_params, **kwargs):
        popt, pcov, info = _canned_ooc(initial_params=initial_params, **kwargs)
        return popt, pcov, {**info, "n_params_effective": n_effective}

    return fit


def _run(
    *,
    per_angle_mode: str,
    analysis_mode: AnalysisMode,
    n_phi: int,
    n_physical: int,
    fit_ooc=_canned_ooc,
):
    popt = np.zeros(n_physical + 2 * n_phi)
    return run_out_of_core_route(
        stratified_data=None,
        data=object(),
        per_angle_scaling=True,
        physical_param_names=[f"p{i}" for i in range(n_physical)],
        initial_params=popt,
        bounds=None,
        logger=_NullLogger(),
        config=_FakeConfig({"per_angle_mode": per_angle_mode}),
        analysis_mode=analysis_mode,
        n_points=1_000_000,
        n_phi=n_phi,
        resolved_physical=None,
        start_time=0.0,
        strategy_reason="forced",
        recovery_tag="out_of_core_delegation",
        fit_ooc=fit_ooc,
    )


@pytest.mark.parametrize("per_angle_mode", ["constant", "individual"])
def test_static_mode_dof_is_the_solver_count_not_the_token(per_angle_mode):
    """The route divides by the solver's ``n_params_effective`` (4 here, fewer
    than the 13 fitted slots because fixed parameters are removed), whatever
    ``per_angle_mode`` token the config carries."""
    n_phi, n_physical = 5, 3
    result = _run(
        per_angle_mode=per_angle_mode,
        analysis_mode=AnalysisMode.STATIC_ANISOTROPIC,
        n_phi=n_phi,
        n_physical=n_physical,
        fit_ooc=_canned_ooc_counting(4),
    )
    assert len(result.parameters) == n_physical + 2 * n_phi
    assert result.reduced_chi_squared == pytest.approx(130.0 / (1_000_000 - 4))


def test_laminar_mode_constant_token_is_not_pinned():
    """laminar_flow honors the requested token unchanged (pin is a no-op)."""
    n_phi, n_physical = 5, 7
    result = _run(
        per_angle_mode="constant",
        analysis_mode=AnalysisMode.LAMINAR_FLOW,
        n_phi=n_phi,
        n_physical=n_physical,
    )
    # The out-of-core loop fits the dense vector it is given (it has no
    # frozen-scaling reduction), so the 2*n_phi scaling slots count as fitted.
    expected_dof = len(result.parameters)
    assert expected_dof == 2 * n_phi + n_physical
    expected_reduced_chi2 = 130.0 / max(1, 1_000_000 - expected_dof)
    assert result.reduced_chi_squared == pytest.approx(expected_reduced_chi2)


def test_wrapper_has_a_single_out_of_core_call_site():
    """Wiring guard for the extraction itself: calling the same pure
    function twice with identical args (the old version of this test) is
    vacuous -- it cannot detect a re-introduced second call site in
    ``wrapper.py`` that resolves DOF through a different (unpinned) path,
    which is exactly the bug this module's extraction fixed (see module
    docstring). Assert the extraction actually collapsed the initial-decision
    and strategy-recheck triggers onto ONE ``run_out_of_core_route(`` call.
    """
    import inspect

    import xpcsjax.optimization.nlsq.wrapper as wrapper_module

    src = inspect.getsource(wrapper_module)
    assert src.count("run_out_of_core_route(") == 1, (
        "wrapper.py must delegate to run_out_of_core_route from exactly one "
        "call site -- a second call site can resolve per-angle DOF through "
        "a different (unpinned) path, reintroducing the initial-vs-recheck "
        "divergence this module's extraction fixed"
    )


@pytest.mark.parametrize(("loss_name", "denominator"), [("soft_l1", 500 - 9), ("linear", 1000 - 9)])
def test_static_out_of_core_reduced_chi2_counts_the_rows_the_solve_used(
    loss_name: str, denominator: int
) -> None:
    """1000 input rows, 500 observed (the rest masked), nine parameters, SSR 130: a robust fit's
    denominator is the accumulator's observed-row count, as its covariance uses. ``linear`` keeps
    its count (every input row)."""

    def fit(*, initial_params, **kwargs):
        popt, pcov, info = _canned_ooc(initial_params=initial_params, **kwargs)
        return popt, pcov, {**info, "n_params_effective": 9, "n_observed": 500}

    popt = np.zeros(9)
    result = run_out_of_core_route(
        stratified_data=None,
        data=object(),
        per_angle_scaling=False,
        physical_param_names=[f"p{i}" for i in range(9)],
        initial_params=popt,
        bounds=None,
        logger=_NullLogger(),
        config=_FakeConfig({}),
        analysis_mode=AnalysisMode.STATIC_ANISOTROPIC,
        n_points=1000,
        n_phi=1,
        resolved_physical=None,
        start_time=0.0,
        strategy_reason="forced",
        recovery_tag="out_of_core_delegation",
        fit_ooc=fit,
        loss_name=loss_name,
    )
    assert result.reduced_chi_squared == pytest.approx(130.0 / denominator)
