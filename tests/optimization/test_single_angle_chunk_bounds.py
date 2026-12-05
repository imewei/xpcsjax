"""A57: a single phi angle still yields bounded, contiguous chunks."""

import numpy as np
import pytest

from xpcsjax.optimization.nlsq.strategies.chunking import (
    create_angle_stratified_indices,
    get_stratified_chunk_iterator,
)


def test_single_angle_chunks_are_bounded_contiguous_with_short_remainder():
    chunks = list(get_stratified_chunk_iterator(np.zeros(250_000), 100_000))
    assert [len(c) for c in chunks] == [100_000, 100_000, 50_000]
    np.testing.assert_array_equal(np.concatenate(chunks), np.arange(250_000))


def test_single_angle_exact_multiple_and_large_unbounded_case():
    assert [len(c) for c in get_stratified_chunk_iterator(np.zeros(600_000), 100_000)] == [
        100_000
    ] * 6


@pytest.mark.parametrize("n", [1, 5, 100_000])
def test_single_angle_small_input_is_one_chunk(n):
    idx, sizes = create_angle_stratified_indices(np.zeros(n), 100_000)
    assert sizes == [n] and len(idx) == n


def test_empty_input_has_an_empty_order_and_no_chunks():
    idx, sizes = create_angle_stratified_indices(np.zeros(0), 100_000)
    assert len(idx) == 0 and sizes == []
    assert list(get_stratified_chunk_iterator(np.zeros(0), 100_000)) == []
