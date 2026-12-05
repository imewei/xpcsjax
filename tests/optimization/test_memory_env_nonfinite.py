"""A70: a non-finite memory-fraction override is invalid and keeps the default."""

from unittest.mock import patch

import pytest

from xpcsjax.optimization.nlsq import heterodyne_memory as het
from xpcsjax.optimization.nlsq import memory as hom


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf"])
def test_heterodyne_nonfinite_env_keeps_the_default_budget(raw):
    with patch.object(het, "detect_available_system_memory", return_value=20.0):
        base = het.select_nlsq_strategy(10_000_000, 33, concurrency=1)
        with patch.dict("os.environ", {het.MEMORY_FRACTION_ENV_VAR: raw}):
            got = het.select_nlsq_strategy(10_000_000, 33, concurrency=1)
    assert (got.strategy, got.threshold_gb) == (base.strategy, base.threshold_gb)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf"])
def test_homodyne_nonfinite_env_keeps_the_default_fraction(raw):
    with patch.dict("os.environ", {hom.MEMORY_FRACTION_ENV_VAR: raw}), pytest.warns(UserWarning):
        _, info = hom.get_adaptive_memory_threshold(concurrency=1)
    assert info["source"] == "default"
    assert info["memory_fraction"] == hom.DEFAULT_MEMORY_FRACTION


def test_finite_env_is_still_clamped_and_used():
    with patch.dict("os.environ", {hom.MEMORY_FRACTION_ENV_VAR: "0.5"}):
        _, info = hom.get_adaptive_memory_threshold(concurrency=1)
    assert info["source"] == "env" and info["memory_fraction"] == 0.5
