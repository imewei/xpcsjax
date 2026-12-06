"""A12: the QC incremental cache must be keyed on the full input and context, not just c2_exp."""

import numpy as np

from tests.data.test_quality_controller_smoke import _minimal_data
from xpcsjax.data.quality_controller import (
    DataQualityController,
    QualityControlResult,
    QualityControlStage,
    QualityMetrics,
)

CONFIG = {"quality_control": {"validation_level": "standard", "auto_repair": "disabled"}}


def _previous(score=100.0, finite=1.0):
    return QualityControlResult(
        stage=QualityControlStage.RAW_DATA,
        passed=True,
        metrics=QualityMetrics(overall_score=score, finite_fraction=finite),
    )


def test_reused_controller_does_not_return_stale_pass_for_changed_fields():
    data, previous = _minimal_data(), _previous()
    controller = DataQualityController(CONFIG)
    assert controller.validate_data_stage(data, QualityControlStage.FINAL_DATA, previous).passed
    missing = {k: v for k, v in data.items() if k != "t2"}
    reused = controller.validate_data_stage(missing, QualityControlStage.FINAL_DATA, previous)
    fresh = DataQualityController(CONFIG).validate_data_stage(
        missing, QualityControlStage.FINAL_DATA, previous
    )
    assert reused.passed == fresh.passed


def test_filtered_retention_follows_the_prefilter_count():
    data, previous = _minimal_data(), _previous()
    controller = DataQualityController(CONFIG)
    controller._prefilter_matrix_count = 2
    first = controller.validate_data_stage(data, QualityControlStage.FILTERED_DATA, previous)
    controller._prefilter_matrix_count = 10
    second = controller.validate_data_stage(data, QualityControlStage.FILTERED_DATA, previous)
    assert (first.metrics.filtering_efficiency, second.metrics.filtering_efficiency) == (50, 10)


def test_preprocessed_fidelity_follows_previous_result_context():
    data = _minimal_data()
    controller = DataQualityController(CONFIG)
    a = controller.validate_data_stage(
        data, QualityControlStage.PREPROCESSED_DATA, _previous(100.0, 1.0)
    )
    b = controller.validate_data_stage(
        data, QualityControlStage.PREPROCESSED_DATA, _previous(100.0, 0.1)
    )
    assert a is not b


def test_identical_input_and_context_is_still_a_cache_hit():
    data, previous = _minimal_data(), _previous()
    controller = DataQualityController(CONFIG)
    first = controller.validate_data_stage(data, QualityControlStage.FINAL_DATA, previous)
    assert controller.validate_data_stage(data, QualityControlStage.FINAL_DATA, previous) is first


def test_repaired_result_is_not_replayed_from_cache():
    controller = DataQualityController(
        {"quality_control": {"validation_level": "standard", "repair_nan_values": True}}
    )
    for _ in range(2):
        damaged = _minimal_data()
        damaged["c2_exp"][0, 1, 2] = np.nan
        report = controller.validate_data_stage(
            damaged, QualityControlStage.FINAL_DATA, _previous()
        )
        assert report.data_modified and np.isfinite(damaged["c2_exp"]).all()


def test_same_bits_of_different_dtype_do_not_alias():
    controller = DataQualityController(CONFIG)
    data = _minimal_data()
    as_float = dict(data, c2_exp=np.zeros((2, 3, 3), dtype=np.float64))
    as_int = dict(data, c2_exp=np.zeros((2, 3, 3), dtype=np.int64))
    key = lambda d: controller._cache_key(d, QualityControlStage.FINAL_DATA, None)  # noqa: E731
    assert key(as_float) != key(as_int)


def test_no_hash_when_caching_and_lookup_are_off(monkeypatch):
    controller = DataQualityController(
        {"quality_control": {"cache_validation_results": False, "incremental_validation": False}}
    )
    monkeypatch.setattr(
        controller, "_cache_key", lambda *a, **k: (_ for _ in ()).throw(AssertionError("hashed"))
    )
    controller.validate_data_stage(_minimal_data(), QualityControlStage.FINAL_DATA, _previous())
