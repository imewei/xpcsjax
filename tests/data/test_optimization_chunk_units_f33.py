"""F33: chunk/batch sizes floor at 1; chunk size is converted from points to rows."""

from __future__ import annotations

import numpy as np
import pytest

from xpcsjax.data.optimization import DatasetOptimizer


@pytest.mark.parametrize("n", [0, 1, 5, 9])
def test_tiny_dataset_recommends_positive_sizes(n: int) -> None:
    info = DatasetOptimizer().analyze_dataset(np.zeros(n))
    assert info.recommended_chunk_size >= 1
    assert info.recommended_batch_size >= 1


def test_chunk_iterator_rejects_zero_chunk_size() -> None:
    opt = DatasetOptimizer()
    z = np.zeros(4)
    with pytest.raises(ValueError, match="chunk_size"):
        list(opt.create_chunked_iterator(z, z, z, z, np.zeros(1), chunk_size=0))


def test_optimize_for_nlsq_converts_points_to_rows(monkeypatch) -> None:
    """A 2-D (rows x 10) array chunked at 40 points must yield 4-row chunks."""
    opt = DatasetOptimizer()
    data = np.zeros((20, 10))
    real = opt.analyze_dataset

    def _large(d, s=None):
        info = real(d, s)
        info.category = "large"
        info.recommended_chunk_size = 40
        return info

    monkeypatch.setattr(opt, "analyze_dataset", _large)
    cfg = opt.optimize_for_nlsq(
        data, np.ones_like(data), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(1)
    )
    chunks = list(cfg["chunked_iterator"])
    assert [c[0].shape[0] for c in chunks] == [4] * 5
