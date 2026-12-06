"""Regression test for cache q-vector validation (audit C1).

A q-keyed selective cache must NOT be silently reused for a different
configured wavevector_q. The old `_validate_cache_q_vector` only logged a
warning on mismatch, so a different q received another q's correlation data.
It must now reject the cache (raise), mirroring the existing legacy-cache
refusal.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from tests._instrument import loader_settings
from xpcsjax.data.xpcs_loader import CacheStaleError, XPCSDataFormatError, XPCSDataLoader


def _loader_with_q(q: float) -> XPCSDataLoader:
    # _validate_cache_q_vector reads self.analyzer_config and (for the
    # filter-config fingerprint check) self.config — bypass the heavy
    # constructor but still stub both attributes.
    loader = XPCSDataLoader.__new__(XPCSDataLoader)
    loader.settings = loader_settings(q=q, dt=0.1, start_frame=1, end_frame=10)
    loader.config = {}
    return loader


def _meta(**over) -> dict:
    """Complete cache metadata for _loader_with_q (every key the checks need)."""
    base = {
        "config_wavevector_q": 0.05,
        "selective_q_caching": True,
        "dt": 0.1,
        "requested_start_frame": 1,
        "requested_end_frame": 10,
        "angle_filtering_hash": None,
    }
    base.update(over)
    return {k: v for k, v in base.items() if v is not None}


def test_q_mismatch_is_rejected():
    loader = _loader_with_q(0.05)
    with pytest.raises(XPCSDataFormatError):
        loader._validate_cache_q_vector(_meta(config_wavevector_q=0.01))


def test_matching_q_is_accepted():
    loader = _loader_with_q(0.05)
    loader._validate_cache_q_vector(_meta())


def test_dt_mismatch_is_a_stale_cache_not_a_failed_load():
    """A changed config dt rebuilds the cache (the loader catches CacheStaleError)."""
    loader = _loader_with_q(0.05)
    with pytest.raises(CacheStaleError, match="dt mismatch"):
        loader._validate_cache_q_vector(_meta(dt=0.5))


def test_dt_mismatch_is_rejected():
    """A cache built for a different dt must not silently reuse its t1/t2 axes."""
    loader = _loader_with_q(0.05)
    with pytest.raises(XPCSDataFormatError):
        loader._validate_cache_q_vector(_meta(dt=0.5))


def test_dt_that_differs_in_the_last_bit_is_rejected():
    """dt compares exactly (float64 equality), not within a tolerance."""
    loader = _loader_with_q(0.05)
    with pytest.raises(XPCSDataFormatError):
        loader._validate_cache_q_vector(_meta(dt=float(np.nextafter(0.1, 1.0))))


def test_q_that_differs_in_the_last_bit_is_rejected():
    loader = _loader_with_q(0.05)
    with pytest.raises(XPCSDataFormatError):
        loader._validate_cache_q_vector(_meta(config_wavevector_q=float(np.nextafter(0.05, 1.0))))


def test_matching_dt_is_accepted():
    _loader_with_q(0.05)._validate_cache_q_vector(_meta())


@pytest.mark.parametrize("missing", ["dt", "config_wavevector_q", "requested_start_frame"])
def test_cache_missing_a_setting_is_stale(missing):
    """A cache that cannot be checked against dt, q or the frame window is rebuilt."""
    meta = _meta()
    del meta[missing]
    with pytest.raises(CacheStaleError):
        _loader_with_q(0.05)._validate_cache_q_vector(meta)


def _angle_hash(loader: XPCSDataLoader) -> str:
    from xpcsjax.data.xpcs_loader import _hash_filter_config

    return _hash_filter_config(
        loader.config.get("optimization_config", {}).get("angle_filtering", {})
    )


def test_angle_filtering_mismatch_is_rejected():
    """optimization_config.angle_filtering shapes the cached (q, phi) selection.

    It lives outside the data_filtering subtree that filter_config_hash covers,
    so a target_ranges edit must not silently reuse the old angle set's cache.
    """
    loader = _loader_with_q(0.05)
    loader.config = {
        "optimization_config": {
            "angle_filtering": {
                "enabled": True,
                "target_ranges": [{"min_angle": 80, "max_angle": 100}],
            }
        }
    }
    stale = _loader_with_q(0.05)
    stale.config = {
        "optimization_config": {
            "angle_filtering": {
                "enabled": True,
                "target_ranges": [{"min_angle": -10, "max_angle": 10}],
            }
        }
    }
    with pytest.raises(XPCSDataFormatError, match="angle-filtering mismatch"):
        loader._validate_cache_q_vector(_meta(angle_filtering_hash=_angle_hash(stale)))


def test_matching_angle_filtering_is_accepted():
    loader = _loader_with_q(0.05)
    loader.config = {
        "optimization_config": {
            "angle_filtering": {"enabled": True, "fallback_to_all_angles": False}
        }
    }
    loader._validate_cache_q_vector(_meta(angle_filtering_hash=_angle_hash(loader)))


def test_missing_angle_filtering_metadata_warns_not_raises(caplog: pytest.LogCaptureFixture):
    """Pre-existing caches without the new fingerprint must still load (warn-only)."""
    loader = _loader_with_q(0.05)
    with caplog.at_level(logging.WARNING):
        loader._validate_cache_q_vector(_meta())
    assert "predates angle-filtering fingerprinting" in caplog.text
