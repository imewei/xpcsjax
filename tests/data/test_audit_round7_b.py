"""Regressions for the 2026-12-09 audit, round 7 (batch b)."""

from __future__ import annotations

import gc
import logging
import os
import threading

import numpy as np

from xpcsjax.cli.optimization_runner import _warn_nlsq_bound_saturation
from xpcsjax.config.parameter_registry import DEFAULT_REGISTRY
from xpcsjax.data import memory_manager as mm
from xpcsjax.data.xpcs_loader import XPCSDataLoader
from xpcsjax.optimization.nlsq.results import OptimizationResult
from xpcsjax.utils import logging as lm

# --- 13: loader expands ~ and ${VAR} for every experimental_data path key -----


def test_loader_expands_cache_and_phi_paths(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("XPCS_R7_ROOT", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows expanduser reads this
    loader = XPCSDataLoader(
        config_dict={
            "experimental_data": {
                "data_folder_path": "${XPCS_R7_ROOT}/data",
                "data_file_name": "x.hdf",
                "cache_file_path": "${XPCS_R7_ROOT}/cache",
                "phi_angles_path": "~/phi",
            },
            "analyzer_parameters": {
                "dt": 0.1,
                "start_frame": 1,
                "end_frame": 10,
                "frame_step": 1,
                "time_unit": "seconds",
                "scattering": {"wavevector_q": 0.01},
            },
        },
        configure_logging=False,
    )
    assert os.path.normpath(loader.exp_config["cache_file_path"]) == os.path.join(
        str(tmp_path), "cache"
    )
    assert os.path.normpath(loader.exp_config["phi_angles_path"]) == os.path.join(
        str(tmp_path), "phi"
    )


# --- 15: GC-threshold owner must tolerate a finalizer re-entering release() ----


class _Cyclic(mm.AdvancedMemoryManager):
    pass


def test_gc_owner_release_reentrant_from_finalizer(monkeypatch) -> None:
    owner = mm._GCThresholdOwner()
    monkeypatch.setattr(mm, "_GC_THRESHOLDS", owner)
    # Unreachable manager in a reference cycle: its __del__ -> shutdown -> release().
    victim = _Cyclic()
    victim.self_ref = victim  # type: ignore[attr-defined]
    del victim

    real = gc.get_threshold

    def _collect_then_get() -> tuple[int, int, int]:
        gc.collect()  # a GC pass starting inside request(), lock already held
        return real()

    monkeypatch.setattr(mm.gc, "get_threshold", _collect_then_get)
    requester = object()
    t = threading.Thread(target=lambda: owner.request(requester, 2.0), daemon=True)
    t.start()
    t.join(timeout=5)
    stuck = t.is_alive()
    if not stuck:
        owner.release(requester)  # restore the process GC thresholds
    assert not stuck, "request() deadlocked on a finalizer-driven release()"


# --- 19: bound-saturation hint uses the configured bounds ----------------------


def _result(name: str, value: float) -> OptimizationResult:
    return OptimizationResult(
        parameters=np.array([value]),
        uncertainties=np.array([0.0]),
        covariance=None,
        chi_squared=1.0,
        reduced_chi_squared=1.0,
        convergence_status="converged",
        iterations=1,
        execution_time=0.1,
        device_info={},
        nlsq_diagnostics={"parameter_names": [name]},
    )


class _Cfg:
    def __init__(self, lo: float, hi: float) -> None:
        self._b = [{"name": "D0", "min": lo, "max": hi, "type": "Normal"}]

    def get_parameter_bounds(self, names=None):
        return self._b


def _hint_messages(caplog, cfg, value) -> str:
    with caplog.at_level(logging.WARNING, logger="xpcsjax"):
        _warn_nlsq_bound_saturation(_result("D0", value), cfg)
    return " ".join(r.getMessage() for r in caplog.records)


def test_bound_hint_uses_configured_bounds(caplog) -> None:
    info = DEFAULT_REGISTRY["D0"]
    narrowed_lo = info.min_bound * 10.0 + 1.0
    msg = _hint_messages(caplog, _Cfg(narrowed_lo, info.max_bound), narrowed_lo)
    assert "[AT LOWER BOUND]" in msg


def test_bound_hint_ignores_registry_bound_when_config_widened(caplog) -> None:
    info = DEFAULT_REGISTRY["D0"]
    msg = _hint_messages(caplog, _Cfg(info.min_bound - 5.0, info.max_bound), info.min_bound)
    assert "[AT LOWER BOUND]" not in msg


# --- 21: reconfiguring to zero managed handlers restores propagation -----------


def test_reconfigure_to_no_handlers_restores_propagate(monkeypatch) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)  # run the production branch
    root = logging.getLogger("xpcsjax")
    saved = (list(root.handlers), root.propagate)
    try:
        mgr = lm.MinimalLogger()
        mgr.configure(console_level="INFO", force=True)
        assert root.propagate is False
        mgr.configure(force=True)
        assert not any(getattr(h, "_xpcsjax_managed", False) for h in root.handlers)
        assert root.propagate is True
    finally:
        root.handlers[:] = saved[0]
        root.propagate = saved[1]
