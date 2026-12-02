"""#109: pre-stratified row input is read correctly or refused by name, never misread.

One row per point (``phi_flat``, ``t1_flat``, ``t2_flat``, ``g2_flat``) is hand-built input.

- Out-of-core read ``g2`` as a ``(n_phi, n_t1, n_t2)`` grid in axis order, so shuffled rows
  got a chi-squared of 21991 where the same data as a grid got 1065. It refuses rows now.
- Stratified least squares models one time axis from ``t1``; rows whose ``t2`` holds other
  times (an upper triangle) read the wrong model values. It refuses them now.
"""

import logging
import time
import types

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from xpcsjax.config import ConfigManager
from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.optimization.exceptions import NLSQPreStratifiedInputError, NLSQTimeAxisError
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.core import _get_param_names, _load_initial_params_from_config
from xpcsjax.optimization.nlsq.memory import NLSQStrategy, StrategyDecision
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper
from xpcsjax.optimization.nlsq.wrapper_stratified_route import run_stratified_ls_route

_N_PHI, _N_T = 2, 12
_MODE = "static_anisotropic"


def _grid(n_phi=_N_PHI, n_t=_N_T):
    """A gridded data object and its times."""
    raw = base._synthetic_data(_MODE, n_t=n_t, n_phi=n_phi)
    t = raw["t1"][:, 0]
    data = types.SimpleNamespace(
        phi=np.asarray(raw["phi"]),
        t1=t,
        t2=t,
        g2=np.asarray(raw["g2"]),
        sigma=np.asarray(raw["sigma"]),
        q=base.Q,
        L=base.L,
        dt=base.DT,
    )
    return data, t


def _rows(data, t, keep=None, shuffle_seed=None):
    """The same measurements as one row per point, optionally a subset and shuffled."""
    phi, i, j = np.meshgrid(
        np.arange(data.phi.size), np.arange(t.size), np.arange(t.size), indexing="ij"
    )
    phi, i, j = phi.ravel(), i.ravel(), j.ravel()
    mask = np.ones(phi.size, bool) if keep is None else keep(i, j)
    order = np.flatnonzero(mask)
    if shuffle_seed is not None:
        order = np.random.default_rng(shuffle_seed).permutation(order)
    phi, i, j = phi[order], i[order], j[order]
    g2 = data.g2[phi, i, j]
    t1_unique, t2_unique = np.unique(t[i]), np.unique(t[j])
    # A subset's sigma sits on its own (unique phi, unique t1, unique t2) grid.
    sigma = (
        data.sigma
        if keep is None
        else np.full((data.phi.size, t1_unique.size, t2_unique.size), 1e-4)
    )
    return types.SimpleNamespace(
        phi_flat=data.phi[phi],
        t1_flat=t[i],
        t2_flat=t[j],
        g2_flat=g2,
        phi=np.unique(data.phi[phi]),
        t1=t1_unique,
        t2=t2_unique,
        g2=g2,
        sigma=sigma,
        phi_raw=data.phi,
        q=base.Q,
        L=base.L,
        dt=base.DT,
    )


def _config(extra=None):
    return ConfigManager(config_override=base._config(_MODE, extra_top=extra))


# --- out-of-core ----------------------------------------------------------------


def _force_out_of_core(monkeypatch):
    decision = StrategyDecision(NLSQStrategy.OUT_OF_CORE, 0.001, 0.0, 1.0, "forced")
    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", lambda *a, **k: decision)


def _ooc_fit(monkeypatch, data):
    _force_out_of_core(monkeypatch)
    config = _config({"optimization": {"max_iterations": 3}})
    initial, scaling = _load_initial_params_from_config(config, _MODE, None)
    x0 = np.array([initial[name] for name in _get_param_names(_MODE)])
    lower = np.array([0.0, 0.5, 100.0, -2.0, -100.0])
    upper = np.array([1.0, 1.5, 1e5, 2.0, 100.0])
    return NLSQWrapper(enable_recovery=False).fit(
        data,
        config,
        x0,
        (lower, upper),
        analysis_mode=_MODE,
        per_angle_scaling_initial=scaling,
    )


@pytest.mark.parametrize(
    "row_fields",
    ["none", "unset", "populated_cache"],
    ids=["plain_grid", "phi_flat_unset", "cache"],
)
def test_out_of_core_still_fits_a_grid(monkeypatch, row_fields):
    data, t = _grid()
    if row_fields == "unset":  # a data class that declares the row field and leaves it None
        data.phi_flat = None
    elif row_fields == "populated_cache":  # flat metadata a grid carries for another route
        rows = _rows(data, t, shuffle_seed=5)
        data.phi_flat, data.t1_flat, data.t2_flat = rows.phi_flat, rows.t1_flat, rows.t2_flat
    result = _ooc_fit(monkeypatch, data)
    assert result.convergence_status != "failed"
    assert np.isfinite(result.chi_squared)


@pytest.mark.parametrize("shuffle_seed", [None, 7], ids=["ordered_rows", "shuffled_rows"])
def test_out_of_core_refuses_rows_by_name(monkeypatch, shuffle_seed):
    data, t = _grid()
    rows = _rows(data, t, shuffle_seed=shuffle_seed)
    with pytest.raises(NLSQPreStratifiedInputError, match="out-of-core"):
        _ooc_fit(monkeypatch, rows)


# --- stratified least squares ---------------------------------------------------


def _stratified_ls(rows, data):
    """A direct ``run_stratified_ls_route`` call, as no public fit under 1M rows can make."""
    config = _config({"optimization": {"nlsq": {"anti_degeneracy": {"per_angle_mode": "auto"}}}})
    compact = np.array([0.3, 1.0, *base.TRUE_PHYSICAL_STATIC.values()])
    width = 0.5 * np.abs(compact) + 1e-3
    return run_stratified_ls_route(
        NLSQWrapper(),
        stratified_data=rows,
        data=data,
        per_angle_scaling=True,
        analysis_mode=AnalysisMode(_MODE),
        config=config,
        initial_params=compact * 1.02,
        bounds=(compact - width, compact + width),
        resolved_physical=None,
        logger=logging.getLogger(__name__),
        start_time=time.time(),
        stratification_diagnostics=None,
    )


def test_stratified_ls_fits_rows_of_both_triangles():
    data, t = _grid()
    result = _stratified_ls(_rows(data, t, shuffle_seed=3), data)
    assert result is not None
    d0 = result.parameters[2 * _N_PHI]
    assert d0 == pytest.approx(base.TRUE_PHYSICAL_STATIC["D0"], rel=0.05)


def test_stratified_ls_accepts_axes_equal_to_round_off():
    # The same shared-axis rule as #108's gate: t2 one ULP off t1 is still one axis.
    data, t = _grid()
    rows = _rows(data, t, shuffle_seed=3)
    rows.t2_flat = np.nextafter(rows.t2_flat, np.inf)
    assert not np.array_equal(np.unique(rows.t1_flat), np.unique(rows.t2_flat))
    assert _stratified_ls(rows, data) is not None


def test_stratified_ls_refuses_upper_triangle_rows_by_name():
    # t1 holds t[0..n-2] and t2 holds t[1..n-1]: no single time axis for the model.
    data, t = _grid()
    rows = _rows(data, t, keep=lambda i, j: i < j, shuffle_seed=3)
    with pytest.raises(NLSQTimeAxisError, match="one time axis"):
        _stratified_ls(rows, data)
