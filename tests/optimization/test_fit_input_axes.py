"""#108: a laminar_flow / static fit models one time axis, so every entry checks it.

Gridded input whose ``t1`` and ``t2`` differ, or a 2-D time grid that is not
``indexing="ij"``, was fitted without an error: the entries read ``t1[:, 0]`` and
``t2[0, :]`` and ignored the rest. Each entry now raises ``NLSQTimeAxisError``, which no
fallback may turn into a result.
"""

import logging
import types

import numpy as np
import pytest

from tests.optimization import test_fixed_parameters_integration as base
from xpcsjax.config import ConfigManager
from xpcsjax.optimization.exceptions import NLSQTimeAxisError
from xpcsjax.optimization.nlsq import core as core_module
from xpcsjax.optimization.nlsq.adapter import NLSQAdapter
from xpcsjax.optimization.nlsq.core import (
    _get_param_names,
    _load_initial_params_from_config,
    _normalize_data_to_object,
    fit_nlsq_cmaes,
    fit_nlsq_jax,
    fit_nlsq_multistart,
)
from xpcsjax.optimization.nlsq.data_prep import require_single_time_axis
from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

_MODE = "laminar_flow"
_CAUSE = "time (axis|grid)"


def _data(n_phi=3, n_t=10):
    return base._synthetic_data(_MODE, n_t=n_t, n_phi=n_phi)


def _shifted(data):
    """``t2`` on other times than ``t1`` (still an ``ij`` grid)."""
    t = data["t1"][:, 0]
    shift = 0.5 * (t[-1] - t[0])
    return {**data, "t2": data["t2"] + shift}


def _xy(data):
    """The grid ``numpy.meshgrid`` builds by default: ``t1`` varies along the columns."""
    t = data["t1"][:, 0]
    t1, t2 = np.meshgrid(t, t)
    return {**data, "t1": t1, "t2": t2}


_BAD = {"shifted": _shifted, "xy_grid": _xy}


def _config(extra=None):
    return ConfigManager(config_override=base._config(_MODE, extra_top=extra))


# --- the shared helper ---------------------------------------------------------


def test_equal_axes_are_accepted_in_every_layout():
    data = _data()
    t = data["t1"][:, 0]
    require_single_time_axis(data)  # 2-D ij grids
    require_single_time_axis({**data, "t1": t, "t2": t})  # 1-D axes
    require_single_time_axis({**data, "t1": data["t1"], "t2": t})  # mixed


@pytest.mark.parametrize("bad", list(_BAD))
def test_helper_rejects_by_name(bad):
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        require_single_time_axis(_BAD[bad](_data()))


def test_helper_reads_the_cli_key_names():
    data = _data()
    cli = {
        "phi_angles_list": data["phi"],
        "c2_exp": data["g2"],
        "t1": data["t1"],
        "t2": _shifted(data)["t2"],
    }
    with pytest.raises(NLSQTimeAxisError):
        require_single_time_axis(cli)


def test_helper_rejects_a_different_length_axis():
    data = _data()
    t = data["t1"][:, 0]
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        require_single_time_axis({**data, "t1": t, "t2": t[:-1]})


def _rows(n_phi=2, n_t=6):
    """Upper-triangle observations, one ``(t1, t2)`` pair each (no single time axis)."""
    data = _data(n_phi=n_phi, n_t=n_t)
    t = data["t1"][:, 0]
    i, j = np.triu_indices(t.size)
    return data, t, i, j, data["g2"][0][i, j]


def test_helper_accepts_row_input_only_where_the_consumer_reads_rows():
    # Each row holds its own (t1, t2), which may differ. The adapter reads them as they
    # are; pre-stratified rows (phi_flat) are read by the routes that take them.
    data, t, i, j, g2 = _rows()
    rows = types.SimpleNamespace(phi=data["phi"], t1=t[i], t2=t[j], g2=g2)
    require_single_time_axis(rows, pointwise=True)
    stratified = types.SimpleNamespace(
        phi_flat=np.zeros(i.size),
        t1_flat=t[i],
        t2_flat=t[j],
        g2_flat=g2,
        phi=data["phi"],
        t1=t[i],
        t2=t[j],
        g2=g2,
    )
    require_single_time_axis(stratified)


def test_core_and_the_wrapper_do_not_read_rows():
    # The standard evaluator reads 1-D t1/t2 as marginals, so a pair per observation
    # (here a strict upper triangle) would be paired with the wrong times.
    data, t, i, j, g2 = _rows()
    rows = types.SimpleNamespace(phi=data["phi"], t1=t[i], t2=t[j], g2=g2)
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        require_single_time_axis(rows)
    obj, config, x0, bounds, scaling = _direct_inputs("shifted")
    obj.t1, obj.t2, obj.g2 = t[i], t[j], g2
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        NLSQWrapper().fit(
            obj, config, x0, bounds, analysis_mode=_MODE, per_angle_scaling_initial=scaling
        )


def test_helper_rejects_flattened_g2_with_marginal_axes():
    # g2 flattened, t1/t2 still the n_t marginals: the entries read this as a grid.
    data = _data()
    shifted = _shifted(data)
    t1, t2 = data["t1"][:, 0], shifted["t2"][0, :]
    flat = {**data, "t1": t1, "t2": t2, "g2": data["g2"].ravel()}
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        require_single_time_axis(flat)
    require_single_time_axis({**flat, "t2": t1})


def test_helper_reads_the_2d_aliases():
    data = _data()
    aliased = {k: v for k, v in data.items() if k not in ("t1", "t2")}
    aliased.update(t1_2d=data["t1"], t2_2d=_shifted(data)["t2"])
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        require_single_time_axis(aliased)


def test_pointwise_layout_is_read_row_by_row_only_where_the_consumer_does():
    # One angle, 2-D coordinates and observations of one shape, xy-consistent: the
    # adapter ravels all three together and so reads each (t1, t2) pair correctly;
    # core and the wrapper collapse the grid to marginals and cannot.
    data = _xy(_data(n_phi=1))
    one_angle = {**data, "g2": data["g2"][0]}
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        require_single_time_axis(one_angle)
    require_single_time_axis(one_angle, pointwise=True)


def test_the_adapter_reads_pointwise(monkeypatch):
    from xpcsjax.optimization.nlsq import adapter as adapter_module

    seen = {}

    def spy(data, **kwargs):
        seen.update(kwargs)
        raise NLSQTimeAxisError("stop")

    monkeypatch.setattr(adapter_module, "require_single_time_axis", spy)
    obj, config, x0, bounds, scaling = _direct_inputs("shifted")
    with pytest.raises(NLSQTimeAxisError):
        NLSQAdapter().fit(obj, config, x0, bounds, analysis_mode=_MODE)
    assert seen == {"pointwise": True}


def test_axes_equal_to_round_off_are_accepted():
    data = _data()
    n, dt = 10, 0.1
    a = np.arange(n) * dt
    b = a.copy()
    b[3] = np.nextafter(b[3], 1.0)  # as arange * dt vs linspace can differ in a last bit
    assert not np.array_equal(a, b)  # the last bits differ
    require_single_time_axis({**data, "t1": a, "t2": b, "dt": dt})
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        require_single_time_axis({**data, "t1": a, "t2": b + dt, "dt": dt})


def test_helper_ignores_input_without_the_arrays():
    require_single_time_axis({"phi": np.zeros(1)})
    require_single_time_axis(types.SimpleNamespace(phi=np.zeros(1)))


# --- every entry ---------------------------------------------------------------


@pytest.mark.parametrize("bad", list(_BAD))
@pytest.mark.parametrize("use_adapter", [False, True])
def test_fit_nlsq_jax_rejects(bad, use_adapter):
    # use_adapter=True: the adapter's own fallback must not turn it into a result.
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        fit_nlsq_jax(_BAD[bad](_data()), _config(), use_adapter=use_adapter)


def _direct_inputs(bad):
    """A normalised data object carrying the bad axes, plus x0, bounds and scaling."""
    config = _config()
    data = _data()
    obj = _normalize_data_to_object(data, config, logging.getLogger(__name__))
    bad_data = _BAD[bad](data)
    obj.t1, obj.t2 = bad_data["t1"], bad_data["t2"]  # skip the normaliser that hides them
    initial, scaling = _load_initial_params_from_config(config, _MODE, data)
    names = _get_param_names(_MODE)
    x0 = np.array([initial[name] for name in names])
    lower = np.array([0.0, 0.5, 100.0, -2.0, -100.0, 0.0, -1.0, -1.0, -10.0])[: x0.size]
    upper = np.array([1.0, 1.5, 1e5, 2.0, 100.0, 1.0, 1.0, 1.0, 10.0])[: x0.size]
    return obj, config, x0, (lower, upper), scaling


@pytest.mark.parametrize("bad", list(_BAD))
@pytest.mark.parametrize("solver", [NLSQWrapper, NLSQAdapter])
def test_direct_solver_call_rejects(bad, solver):
    obj, config, x0, bounds, scaling = _direct_inputs(bad)
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        solver().fit(
            obj,
            config,
            x0,
            bounds,
            analysis_mode=_MODE,
            per_angle_scaling_initial=scaling,
        )


@pytest.mark.parametrize("bad", list(_BAD))
def test_multistart_rejects(bad, monkeypatch):
    monkeypatch.setattr(core_module, "HAS_MULTISTART", True)
    config = _config({"optimization": {"nlsq": {"multi_start": {"enable": True, "n_starts": 2}}}})
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        fit_nlsq_multistart(_BAD[bad](_data()), config)


@pytest.mark.parametrize("bad", list(_BAD))
def test_cmaes_rejects(bad, monkeypatch):
    monkeypatch.setattr(core_module, "HAS_CMAES", True)
    config = _config({"optimization": {"nlsq": {"cmaes": {"enable": True}}}})
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        fit_nlsq_cmaes(_BAD[bad](_data()), config)


def test_equal_axes_still_fit():
    result = fit_nlsq_jax(_data(), _config(), use_adapter=False)
    assert result.convergence_status != "failed"


def _upper_triangle_rows():
    """One angle, one (t1, t2) pair per observation, strictly t1 < t2: not a grid."""
    data = _data(n_phi=1, n_t=8)
    t = data["t1"][:, 0]
    i, j = np.triu_indices(t.size, 1)
    return {k: v for k, v in data.items() if k not in ("t1", "t2", "g2", "sigma")} | {
        "t1": t[i],
        "t2": t[j],
        "g2": data["g2"][0][i, j],
    }


def test_opt_in_adapter_dispatch_still_fits_row_input():
    # The adapter ravels the rows with g2 and reads each pair, so the dispatch must not
    # check them as a grid before it picks the adapter.
    result = fit_nlsq_jax(_upper_triangle_rows(), _config(), use_adapter=True)
    assert result.device_info.get("fallback_occurred") is False
    assert np.isfinite(result.chi_squared)


def test_rows_that_fall_back_to_the_wrapper_are_checked_as_a_grid(monkeypatch):
    # An adapter that declines hands the rows to the wrapper, which reads 1-D times as
    # marginals: that must raise, not fit the wrong pairs.
    def decline(self, *args, **kwargs):
        raise RuntimeError("adapter declines")

    monkeypatch.setattr(NLSQAdapter, "fit", decline)
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        fit_nlsq_jax(_upper_triangle_rows(), _config(), use_adapter=True)


def test_native_wrapper_dispatch_rejects_row_input():
    with pytest.raises(NLSQTimeAxisError, match=_CAUSE):
        fit_nlsq_jax(_upper_triangle_rows(), _config(), use_adapter=False)
