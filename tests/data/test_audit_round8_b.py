"""Regressions for 2026-12-09 audit round 8 (batch B): indices 13, 15, 18, 21."""

from __future__ import annotations

import multiprocessing
import os
from typing import Any

import numpy as np
import pytest

from xpcsjax.data.preprocessing import PreprocessingPipeline
from xpcsjax.data.quality_controller import (
    DataQualityController,
    QualityControlResult,
    QualityControlStage,
    QualityMetrics,
)


# -- 13: post-repair revalidation must not duplicate data-quality warnings ----
def test_revalidate_after_repair_does_not_duplicate_unusual_correlation_warning() -> None:
    qc = DataQualityController({"quality_control": {"enabled": True}})
    data = {"c2_exp": np.full((4, 4), 50.0)}  # mean far outside [0.1, 5.0]
    result = QualityControlResult(
        stage=QualityControlStage.FINAL_DATA, passed=True, metrics=QualityMetrics()
    )
    qc._basic_data_quality_checks(data, result)
    qc._revalidate_after_repair(data, result)
    unusual = [i for i in result.issues if "Unusual correlation values" in i.message]
    assert len(unusual) == 1


def test_revalidate_after_repair_drops_stale_warning_once_mean_in_range() -> None:
    qc = DataQualityController({"quality_control": {"enabled": True}})
    result = QualityControlResult(
        stage=QualityControlStage.FINAL_DATA, passed=True, metrics=QualityMetrics()
    )
    qc._basic_data_quality_checks({"c2_exp": np.full((4, 4), 50.0)}, result)
    qc._revalidate_after_repair({"c2_exp": np.full((4, 4), 1.0)}, result)
    assert not [i for i in result.issues if "Unusual correlation values" in i.message]


# -- 15: null stage config is treated as absent --------------------------------
def test_null_stage_config_is_accepted() -> None:
    pipe = PreprocessingPipeline({"preprocessing": {"stages": {"normalize_data": None}}})
    assert pipe.enabled_stages


def test_non_dict_non_null_stage_config_still_rejected() -> None:
    from xpcsjax.data.preprocessing import PreprocessingConfigurationError

    with pytest.raises(PreprocessingConfigurationError):
        PreprocessingPipeline({"preprocessing": {"stages": {"normalize_data": 3}}})


# -- 18: interactive builder enforces the constraints its prompts state --------
def _run_builder(monkeypatch: pytest.MonkeyPatch, answers: list[str]) -> tuple[dict, list[str]]:
    from xpcsjax.cli.config_template import interactive_builder

    it = iter(answers)
    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(it)

    monkeypatch.setattr("builtins.input", fake_input)
    return interactive_builder("static_isotropic"), prompts


def test_interactive_builder_reprompts_on_constraint_violations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = [
        "/d.h5",
        "0.02",
        "0.1",
        "0",
        "1",  # start_frame: 0 rejected
        "-1",
        "1",
        "5",  # end_frame: -1 and end<=start rejected
        "7",
        "1",  # frame_step: 7 rejected
        "minutes",
        "seconds",  # time_unit
        "0, abc",
        "nan",
        "inf",
        "0, 10",  # phi
        "./out",
    ]
    cfg, prompts = _run_builder(monkeypatch, answers)
    ap = cfg["analyzer_parameters"]
    assert (ap["start_frame"], ap["end_frame"], ap["frame_step"]) == (1, 5, 1)
    assert ap["time_unit"] == "seconds"
    assert ap["scattering"]["phi_angles"] == [0.0, 10.0]
    assert sum("Phi angles" in p for p in prompts) == 4


# -- 21: render pool honours CPU affinity --------------------------------------
def test_render_pool_sized_by_affinity_not_node_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xpcsjax.viz import nlsq_plots

    sizes: list[int] = []

    class _Ctx:
        def Pool(self, processes: int) -> Any:  # noqa: N802
            sizes.append(processes)
            raise OSError("stop here")  # sequential fallback renders the angles

    monkeypatch.setattr(multiprocessing, "cpu_count", lambda: 64)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1}, raising=False)
    monkeypatch.setattr(multiprocessing, "get_context", lambda _m: _Ctx())
    nlsq_plots._render_angles(
        lambda _a: None,
        lambda i: i,
        8,
        np.zeros((8, 2, 2)),
        parallel=True,
        label="t",
    )
    assert sizes == [2]
