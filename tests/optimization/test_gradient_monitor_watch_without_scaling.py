"""A60: Watched gradients remain monitored without a scaling slice."""

import warnings

import numpy as np

from xpcsjax.optimization.nlsq.gradient_monitor import (
    GradientCollapseMonitor,
    GradientMonitorConfig,
    gradient_monitor_diagnostics,
)


def _monitor(watch, scaling):
    cfg = GradientMonitorConfig(
        enable=True,
        watch_parameters=watch,
        watch_min_iteration=0,
        watch_consecutive_triggers=2,
    )
    return GradientCollapseMonitor(cfg, physical_indices=[1], per_angle_indices=scaling)


def test_watch_collapse_is_recorded_without_scaling_slice():
    mon = _monitor([1], [])
    for i in range(3):
        mon.check(np.array([1.0, 0.0]), i)
    diag = mon.get_diagnostics()
    assert diag["n_checks"] == 3
    assert diag["watch_collapse_detected"] == {1: True}
    assert diag["collapse_detected"] is False  # the ratio check stays disabled
    assert np.isnan(diag["min_ratio"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        block = gradient_monitor_diagnostics(mon)
        mon.log_summary()
    assert block["n_observations"] == 3 and np.isnan(block["min_gradient_ratio"])


def test_scaling_slice_behaviour_unchanged():
    mon = _monitor([1], [0])
    for i in range(3):
        mon.check(np.array([1.0, 0.0]), i)
    assert mon.get_diagnostics()["watch_collapse_detected"] == {1: True}


def test_unwatched_monitor_without_scaling_keeps_lightweight_early_return():
    mon = _monitor(None, [])
    assert mon.check(np.array([1.0, 0.0]), 0) == "OK"
    assert mon.get_diagnostics() == {"enabled": True, "n_checks": 0}
