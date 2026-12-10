"""Regressions for the 2026-12-09 data-module audit (null sections, config shape, hashing)."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from xpcsjax.data.angle_filtering import (
    apply_angle_filtering,
    apply_angle_filtering_for_optimization,
    apply_angle_filtering_for_plot,
)
from xpcsjax.data.memory_manager import AdvancedMemoryManager
from xpcsjax.data.preprocessing import PreprocessingPipeline
from xpcsjax.data.quality_controller import DataQualityController, QualityControlStage
from xpcsjax.data.xpcs_loader import XPCSConfigurationError, load_xpcs_config


def test_cache_key_does_not_copy_c2_stack() -> None:
    controller = DataQualityController.__new__(DataQualityController)
    controller._prefilter_matrix_count = 1
    c2 = np.ones((4, 1024, 1024))  # 32 MiB, C-contiguous
    tracemalloc.start()
    try:
        controller._cache_key({"c2_exp": c2}, QualityControlStage.FINAL_DATA, None)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * 1024 * 1024, f"cache key made a {peak} byte transient copy"


def test_cache_key_still_distinguishes_content() -> None:
    controller = DataQualityController.__new__(DataQualityController)
    controller._prefilter_matrix_count = 1
    a = np.arange(12.0).reshape(3, 4)
    b = a.copy()
    b[2, 3] += 1.0
    key = lambda d: controller._cache_key(d, QualityControlStage.FINAL_DATA, None)  # noqa: E731
    assert key({"c2_exp": a}) == key({"c2_exp": a.copy()})
    assert key({"c2_exp": a}) != key({"c2_exp": b})
    # Non-contiguous, empty and 0-d inputs must hash without raising.
    key({"c2_exp": a.T, "e": np.empty((0, 3)), "s": np.float64(2.0)})


@pytest.mark.parametrize(
    "name,text", [("empty.yaml", ""), ("null.json", "null"), ("list.yaml", "- 1\n")]
)
def test_load_xpcs_config_rejects_non_mapping(tmp_path, name, text) -> None:
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(XPCSConfigurationError, match="mapping"):
        load_xpcs_config(path)


def test_preprocessing_null_stages_block() -> None:
    stages = None
    pipeline = PreprocessingPipeline({"preprocessing": {"stages": stages}})
    assert pipeline._get_enabled_stages()
    stage = next(iter(pipeline._get_enabled_stages()))
    data = {"c2_exp": np.ones((1, 4, 4)), "t1": np.arange(4.0), "t2": np.arange(4.0)}
    pipeline._execute_stage(stage, data)


def test_memory_manager_null_memory_section() -> None:
    manager = AdvancedMemoryManager({"memory": None})
    assert manager.memory_config == {}


def test_angle_filtering_null_phi_filtering() -> None:
    phi = np.array([0.0, 45.0])
    c2 = np.ones((2, 3, 3))
    idx, _, _ = apply_angle_filtering(phi, c2, {"phi_filtering": None})
    assert idx == [0, 1]
    data = {"phi_angles_list": phi, "c2_exp": c2}
    out = apply_angle_filtering_for_optimization(data, {"phi_filtering": None})
    assert out["c2_exp"].shape == c2.shape
    idx, _, _ = apply_angle_filtering_for_plot(phi, c2, {"config": {"phi_filtering": None}})
    assert idx == [0, 1]
