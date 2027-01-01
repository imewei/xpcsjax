"""Tests for heterodyne joint multistart wiring (Phase 1)."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import xpcsjax.optimization.nlsq.heterodyne_multistart as hm
from xpcsjax.optimization.nlsq.heterodyne_multistart import build_multistart_config
from xpcsjax.optimization.nlsq.multistart import (
    MultiStartResult,
    SingleStartResult,
)


class _StubParamManager:
    varying_names = ["D0_sample", "alpha_sample"]

    def __init__(self) -> None:
        self._initial = np.array([1000.0, 1.0])
        self.updated_with: dict[str, float] | None = None

    def get_bounds(self):
        return (np.array([100.0, -2.0]), np.array([50000.0, 2.0]))

    def get_bounds_as_tuples(self, names):
        return [(0.0, 1.0) for _ in names]

    def get_initial_values(self):
        return self._initial.copy()

    def reseed_initial_values(self, params):
        self.updated_with = dict(params)
        self._initial = np.array([params[name] for name in self.varying_names])


class _StubModel:
    def __init__(self) -> None:
        self.param_manager = _StubParamManager()


class _StubResult:
    """Minimal OptimizationResult stand-in."""

    def __init__(self, params, chi2, success=True):
        self.parameters = np.asarray(params)
        self.chi_squared = chi2
        self.reduced_chi_squared = chi2
        self.success = success
        self.message = "ok"
        self.nlsq_diagnostics: dict = {}


def test_fit_nlsq_multistart_heterodyne_runs_and_annotates(monkeypatch):
    model = _StubModel()
    c2 = np.ones((2, 4, 4))
    phi = np.array([0.0, 90.0])

    captured: dict = {}

    def _fake_run_multistart(
        data, bounds, config, single_fit_func, cost_func=None, custom_starts=None
    ):
        captured["bounds"] = bounds
        captured["config"] = config
        captured["custom_starts"] = custom_starts
        captured["data_keys"] = set(data)
        sr = single_fit_func(data, np.array([2000.0, 0.5]))
        captured["worker_result"] = sr
        best = SingleStartResult(
            start_idx=3,
            initial_params=np.array([2000.0, 0.5]),
            final_params=np.array([2000.0, 0.5, 0.18, 1.19]),
            chi_squared=1.5,
            reduced_chi_squared=1.5,
            success=True,
            message="best",
        )
        return MultiStartResult(
            best=best,
            all_results=[best],
            config=config,
            strategy_used="full",
            n_unique_basins=1,
            degeneracy_detected=False,
        )

    def _fake_fit_nlsq_multi_phi(m, c2_in, phi_in, cfg, w):
        return _StubResult([2000.0, 0.5, 0.18, 1.19], chi2=1.5)

    monkeypatch.setattr(hm, "run_multistart_nlsq", _fake_run_multistart)
    monkeypatch.setattr(hm, "fit_nlsq_multi_phi", _fake_fit_nlsq_multi_phi)

    ms_cfg = hm.build_multistart_config({"enable": True, "n_starts": 5})
    out = hm.fit_nlsq_multistart_heterodyne(
        model, c2, phi, nlsq_cfg=object(), weights=None, ms_cfg=ms_cfg
    )

    assert captured["bounds"].shape == (2, 2)
    assert captured["custom_starts"] == [[1000.0, 1.0]]
    assert "c2_exp" in captured["data_keys"]
    assert isinstance(captured["worker_result"], SingleStartResult)
    assert captured["worker_result"].chi_squared == 1.5
    # authoritative final re-fit happened from the winning start [2000.0, 0.5]
    assert model.param_manager.updated_with == {"D0_sample": 2000.0, "alpha_sample": 0.5}
    assert out.nlsq_diagnostics["multistart"]["n_starts"] == 5
    assert out.nlsq_diagnostics["multistart"]["best_start_idx"] == 3
    assert out.nlsq_diagnostics["multistart"]["n_unique_basins"] == 1


@pytest.mark.parametrize("loss", ["linear", "soft_l1"])
def test_all_starts_raise_propagates_error_for_every_loss(monkeypatch, loss):
    def _boom(*args, **kwargs):
        raise RuntimeError("solver blew up")

    monkeypatch.setattr(hm, "fit_nlsq_multi_phi", _boom)
    cfg = types.SimpleNamespace(loss=loss, verbose=0)
    ms_cfg = hm.build_multistart_config({"enable": True, "n_starts": 3, "use_screening": False})
    with pytest.raises(RuntimeError, match="solver blew up"):
        hm.fit_nlsq_multistart_heterodyne(
            _StubModel(), np.ones((2, 4, 4)), np.array([0.0, 90.0]), cfg, None, ms_cfg
        )


def test_multistart_metadata_attached_when_diagnostics_is_none(monkeypatch):
    # OptimizationResult.nlsq_diagnostics defaults to None; the metadata must
    # still be attached (initialised) rather than silently dropped.
    model = _StubModel()

    def _fake_run_multistart(
        data, bounds, config, single_fit_func, cost_func=None, custom_starts=None
    ):
        best = SingleStartResult(
            start_idx=0,
            initial_params=np.array([1500.0, 0.7]),
            final_params=np.array([1500.0, 0.7, 0.18, 1.19]),
            chi_squared=2.0,
            reduced_chi_squared=2.0,
            success=True,
            message="best",
        )
        return MultiStartResult(
            best=best,
            all_results=[best],
            config=config,
            strategy_used="full",
            n_unique_basins=1,
            degeneracy_detected=False,
        )

    def _fake_fit(m, c2_in, phi_in, cfg, w):
        res = _StubResult([1500.0, 0.7, 0.18, 1.19], chi2=2.0)
        res.nlsq_diagnostics = None  # simulate a result with no diagnostics dict
        return res

    monkeypatch.setattr(hm, "run_multistart_nlsq", _fake_run_multistart)
    monkeypatch.setattr(hm, "fit_nlsq_multi_phi", _fake_fit)

    ms_cfg = hm.build_multistart_config({"enable": True, "n_starts": 3})
    out = hm.fit_nlsq_multistart_heterodyne(
        model, np.ones((1, 4, 4)), np.array([0.0]), nlsq_cfg=object(), weights=None, ms_cfg=ms_cfg
    )
    assert isinstance(out.nlsq_diagnostics, dict)
    assert out.nlsq_diagnostics["multistart"]["n_starts"] == 3


def test_build_multistart_config_reads_nested_keys() -> None:
    ms_dict = {
        "enable": True,
        "n_starts": 7,
        "seed": 99,
        "sampling_strategy": "latin_hypercube",
        "n_workers": 4,
        "use_screening": False,
        "screen_keep_fraction": 0.3,
        "refine_top_k": 2,
        "refinement_ftol": 1e-10,
        "degeneracy_threshold": 0.25,
    }
    cfg = build_multistart_config(ms_dict)
    assert cfg.enable is True
    assert cfg.n_starts == 7
    assert cfg.seed == 99
    assert cfg.use_screening is False
    assert cfg.screen_keep_fraction == 0.3
    assert cfg.refine_top_k == 2
    assert cfg.degeneracy_threshold == 0.25
    # Heterodyne worker closes over a JAX model -> not process-picklable.
    # n_workers MUST be clamped to 1 (sequential) regardless of config.
    assert cfg.n_workers == 1


def test_build_multistart_config_defaults_on_empty() -> None:
    cfg = build_multistart_config({})
    assert cfg.enable is False
    assert cfg.n_starts == 10
    assert cfg.seed == 42
    assert cfg.n_workers == 1


@pytest.mark.parametrize("value", ["latin_hypercub", "Latin_Hypercube", "", 5, ["random"]])
def test_unknown_sampling_strategy_warns(caplog, value) -> None:
    """The sampler draws random starts for it; nothing said so."""
    with caplog.at_level("WARNING"):
        cfg = build_multistart_config({"enable": True, "sampling_strategy": value})
    (record,) = [r for r in caplog.records if "sampling_strategy" in r.getMessage()]
    assert record.levelname == "WARNING"
    assert repr(value) in record.getMessage()
    assert "'random'" in record.getMessage()
    assert cfg.sampling_strategy == str(value)  # the fit still runs, as in the homodyne modes


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        ({}, "latin_hypercube"),
        ({"sampling_strategy": None}, "latin_hypercube"),  # YAML null means "unset"
        ({"sampling_strategy": "latin_hypercube"}, "latin_hypercube"),
        ({"sampling_strategy": "random"}, "random"),
    ],
)
def test_known_or_unset_sampling_strategy_is_silent(caplog, section, expected) -> None:
    with caplog.at_level("WARNING"):
        cfg = build_multistart_config(section)
    assert cfg.sampling_strategy == expected
    assert not [r for r in caplog.records if "sampling_strategy" in r.getMessage()]


class _CfgMgr:
    def __init__(self, cfg):
        self.config = cfg


def _install_model_stub(monkeypatch):
    stub_model = _StubModel()
    fake_model_mod = types.ModuleType("xpcsjax.core.heterodyne_model_stateful")

    class _M:
        @classmethod
        def from_config(cls, _cfg):
            return stub_model

    stub_model.t = np.zeros(4)
    stub_model.sync_time_axis = lambda _t: None
    fake_model_mod.HeterodyneModel = _M
    monkeypatch.setitem(sys.modules, "xpcsjax.core.heterodyne_model_stateful", fake_model_mod)
    return stub_model


def test_dispatch_routes_to_multistart_when_enabled(monkeypatch):
    import xpcsjax.optimization.nlsq as nlsq_pkg

    _install_model_stub(monkeypatch)
    called = {}

    def _fake_multistart(model, c2, phi, nlsq_cfg, weights, ms_cfg):
        called["ms_cfg"] = ms_cfg
        return _StubResult([1.0], 0.1)

    monkeypatch.setattr(
        "xpcsjax.optimization.nlsq.heterodyne_multistart.fit_nlsq_multistart_heterodyne",
        _fake_multistart,
    )
    monkeypatch.setattr(
        "xpcsjax.optimization.nlsq.heterodyne_core.fit_nlsq_multi_phi",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("joint path should not run")),
    )

    cfg = _CfgMgr(
        {
            "analysis_mode": "two_component",
            "optimization": {"nlsq": {"multi_start": {"enable": True, "n_starts": 4}}},
        }
    )
    data = {"c2_exp": np.ones((1, 4, 4)), "phi_angles_list": np.array([0.0])}

    nlsq_pkg.fit_nlsq(data, cfg)
    assert called["ms_cfg"].n_starts == 4


def test_dispatch_cmaes_takes_precedence_over_multistart(monkeypatch):
    import xpcsjax.optimization.nlsq as nlsq_pkg

    _install_model_stub(monkeypatch)

    monkeypatch.setattr(
        "xpcsjax.optimization.nlsq.heterodyne_multistart.fit_nlsq_multistart_heterodyne",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("multistart must not run when cmaes on")
        ),
    )
    joint_called = {}
    monkeypatch.setattr(
        "xpcsjax.optimization.nlsq.heterodyne_core.fit_nlsq_multi_phi",
        lambda *a, **k: joint_called.setdefault("yes", True) or _StubResult([1.0], 0.1),
    )

    cfg = _CfgMgr(
        {
            "analysis_mode": "two_component",
            "optimization": {
                "nlsq": {
                    "cmaes": {"enable": True},
                    "multi_start": {"enable": True},
                }
            },
        }
    )
    data = {"c2_exp": np.ones((1, 4, 4)), "phi_angles_list": np.array([0.0])}

    nlsq_pkg.fit_nlsq(data, cfg)
    assert joint_called.get("yes") is True


def test_reseed_initial_values_moves_get_initial_values():
    """Regression test for the multistart no-op bug.

    ``fit_nlsq_multi_phi`` seeds its physics starting point from
    ``param_manager.get_initial_values()``, which reads a frozen
    construction-time snapshot (see ``heterodyne_parameter_manager.py``).
    Plain ``update_values()`` deliberately does not move that snapshot, so
    before this fix every multistart candidate silently re-solved the same
    starting point. ``reseed_initial_values()`` must move it.
    """
    from xpcsjax.config.heterodyne_parameter_manager import ParameterManager

    pm = ParameterManager()
    before = dict(zip(pm.varying_names, pm.get_initial_values(), strict=True))

    new_value = before["D0_sample"] + 12345.0
    pm.update_values({"D0_sample": new_value})
    # Documented contract: update_values alone must NOT move get_initial_values().
    after_update = dict(zip(pm.varying_names, pm.get_initial_values(), strict=True))
    assert after_update["D0_sample"] == before["D0_sample"]

    pm.reseed_initial_values({"D0_sample": new_value})
    after_reseed = dict(zip(pm.varying_names, pm.get_initial_values(), strict=True))
    assert after_reseed["D0_sample"] == new_value


def test_reseed_initial_values_accepts_ndarray_form():
    """``reseed_initial_values`` must handle the ndarray input form too, not just dict."""
    from xpcsjax.config.heterodyne_parameter_manager import ParameterManager

    pm = ParameterManager()
    full = pm.get_full_values().copy()
    idx = pm.varying_indices[0]
    full[idx] += 12345.0

    pm.reseed_initial_values(full)

    assert pm.get_initial_values()[0] == full[idx]


def test_multistart_candidates_receive_distinct_initial_values(monkeypatch):
    """End-to-end regression test for the multistart no-op bug.

    Each LHS-sampled candidate must actually reach ``fit_nlsq_multi_phi`` with
    ITS OWN starting point (via ``param_manager.get_initial_values()``), not
    the same frozen config value repeated for every candidate. This is the
    exact behavior the original bug broke — ``test_reseed_initial_values_
    moves_get_initial_values`` only proves the ``ParameterManager`` contract
    in isolation, not that ``fit_nlsq_multistart_heterodyne`` actually wires
    distinct candidates through to the solve.
    """
    model = _StubModel()
    c2 = np.ones((2, 4, 4))
    phi = np.array([0.0, 90.0])
    candidate_starts = [[2000.0, 0.5], [3000.0, -0.5], [4000.0, 1.5]]
    seen_initial_values = []

    def _fake_fit_nlsq_multi_phi(m, c2_in, phi_in, cfg, w):
        seen_initial_values.append(m.param_manager.get_initial_values().tolist())
        return _StubResult([2000.0, 0.5, 0.18, 1.19], chi2=1.5)

    def _fake_run_multistart(
        data, bounds, config, single_fit_func, cost_func=None, custom_starts=None
    ):
        for start in candidate_starts:
            single_fit_func(data, np.array(start))
        best = SingleStartResult(
            start_idx=1,
            initial_params=np.array(candidate_starts[1]),
            final_params=np.array([*candidate_starts[1], 0.18, 1.19]),
            chi_squared=1.0,
            reduced_chi_squared=1.0,
            success=True,
            message="best",
        )
        return MultiStartResult(
            best=best,
            all_results=[best],
            config=config,
            strategy_used="full",
            n_unique_basins=1,
            degeneracy_detected=False,
        )

    monkeypatch.setattr(hm, "run_multistart_nlsq", _fake_run_multistart)
    monkeypatch.setattr(hm, "fit_nlsq_multi_phi", _fake_fit_nlsq_multi_phi)

    ms_cfg = hm.build_multistart_config({"enable": True, "n_starts": 3})
    hm.fit_nlsq_multistart_heterodyne(
        model, c2, phi, nlsq_cfg=object(), weights=None, ms_cfg=ms_cfg
    )

    # 3 per-candidate solves + 1 final authoritative re-fit from the winning start.
    assert seen_initial_values[:3] == candidate_starts
    assert seen_initial_values[3] == candidate_starts[1]
    assert len({tuple(v) for v in seen_initial_values[:3]}) == 3


@pytest.mark.parametrize("bad", [10**400, float("nan"), float("inf"), "oops"])
def test_dispatch_unrepresentable_multistart_options_use_defaults(monkeypatch, bad):
    """Public ``fit_nlsq`` routing: bad YAML numerics must not raise or reach the solver as NaN."""
    import xpcsjax.optimization.nlsq as nlsq_pkg

    _install_model_stub(monkeypatch)
    called = {}

    def _fake_multistart(model, c2, phi, nlsq_cfg, weights, ms_cfg):
        called["ms_cfg"] = ms_cfg
        return _StubResult([1.0], 0.1)

    monkeypatch.setattr(
        "xpcsjax.optimization.nlsq.heterodyne_multistart.fit_nlsq_multistart_heterodyne",
        _fake_multistart,
    )
    ms = {
        "enable": True,
        "screen_keep_fraction": bad,
        "refinement_ftol": bad,
        "degeneracy_threshold": bad,
    }
    cfg = _CfgMgr({"analysis_mode": "two_component", "optimization": {"nlsq": {"multi_start": ms}}})
    data = {"c2_exp": np.ones((1, 4, 4)), "phi_angles_list": np.array([0.0])}
    nlsq_pkg.fit_nlsq(data, cfg)
    got = called["ms_cfg"]
    assert (got.screen_keep_fraction, got.refinement_ftol, got.degeneracy_threshold) == (
        0.5,
        1e-12,
        0.1,
    )


@pytest.mark.parametrize(
    ("second_vector", "second_success"),
    [([2.0, 2.0], True), ([1.0, 1.0], False)],
    ids=["different_fit", "same_vector_failed"],
)
def test_a_duplicated_start_never_replaces_the_fit_the_ranker_picked(
    monkeypatch, second_vector, second_success
):
    """Two starts share one seed: the first fit wins and is the one returned.

    ``same_vector_failed``: the second fit lands on the same vector but failed; it must not
    overwrite the successful entry the ranker picked (equal vectors share a cache key).
    """
    from xpcsjax.optimization.nlsq.robust_loss import COST_ATTR

    model = _StubModel()
    model.param_manager.get_full_values = lambda: np.zeros(2)
    model.scaling = types.SimpleNamespace(contrast=np.zeros(1), offset=np.zeros(1))
    model.set_params = lambda _values: None
    fits = [
        _StubResult([1.0, 1.0], chi2=1.0),
        _StubResult(second_vector, chi2=5.0, success=second_success),
    ]
    fits[0].__dict__[COST_ATTR], fits[1].__dict__[COST_ATTR] = 1.0, 5.0
    queue = list(fits)

    def _fake_run_multistart(
        data, bounds, config, single_fit_func, cost_func=None, custom_starts=None
    ):
        seed = np.asarray(custom_starts[0], dtype=np.float64)
        first, second = (single_fit_func(data, seed) for _ in range(2))  # the same seed twice
        return MultiStartResult(
            best=first,
            all_results=[first, second],
            config=config,
            strategy_used="full",
            n_unique_basins=2,
            degeneracy_detected=False,
        )

    monkeypatch.setattr(hm, "run_multistart_nlsq", _fake_run_multistart)
    monkeypatch.setattr(hm, "fit_nlsq_multi_phi", lambda *a, **k: queue.pop(0))
    out = hm.fit_nlsq_multistart_heterodyne(
        model,
        np.ones((1, 4, 4)),
        np.array([0.0]),
        nlsq_cfg=types.SimpleNamespace(loss="soft_l1", verbose=0),
        weights=None,
        ms_cfg=hm.build_multistart_config({"enable": True, "n_starts": 2}),
    )
    assert out is fits[0]
