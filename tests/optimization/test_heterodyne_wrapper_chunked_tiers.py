"""A63 sibling: NLSQWrapper tiers that evaluate the residual in row batches get matching rows."""

import dataclasses

import numpy as np
import pytest

from xpcsjax.optimization.nlsq import heterodyne_adapter as ad
from xpcsjax.optimization.nlsq.heterodyne_config import NLSQConfig
from xpcsjax.optimization.nlsq.heterodyne_memory import NLSQStrategy

_T = np.linspace(0.0, 1.0, 64)


def _residual(p):
    return p[0] * _T + p[1] - (2.0 * _T + 1.0)


def _fit(tier, monkeypatch):
    wrapper = ad.NLSQWrapper(["a", "b"], enable_recovery=False, max_retries=1)
    monkeypatch.setattr(wrapper, "_build_tier_list", lambda _s: [tier])
    if tier == NLSQStrategy.STREAMING:
        real = ad.AdaptiveHybridStreamingOptimizer
        small = ad.HybridStreamingConfig(
            chunk_size=16, warmup_iterations=5, max_warmup_iterations=10,
            gauss_newton_max_iterations=15, normalize=False,
        )  # fmt: skip
        monkeypatch.setattr(ad, "AdaptiveHybridStreamingOptimizer", lambda: real(small))
    else:
        real_large = ad.curve_fit_large
        monkeypatch.setattr(
            ad,
            "curve_fit_large",
            lambda *, strategy, **kw: real_large(
                strategy=dataclasses.replace(
                    strategy,
                    size_threshold=1,
                    chunked=dataclasses.replace(strategy.chunked, chunk_size=16),
                ),
                **kw,
            ),
        )
    return wrapper.fit(
        _residual,
        np.array([1.5, 2.0]),
        (np.array([0.0, 0.0]), np.array([3.0, 3.0])),
        NLSQConfig(max_nfev=200),
    )


@pytest.mark.parametrize("tier", [NLSQStrategy.STREAMING, NLSQStrategy.LARGE])
def test_chunked_tier_fits_64_rows_in_16_row_batches(tier, monkeypatch):
    result = _fit(tier, monkeypatch)
    assert result.success, result.message
    np.testing.assert_allclose(result.parameters, [2.0, 1.0], rtol=1e-3, atol=1e-3)


def test_large_tier_metadata_flags_chunked_gls_only_when_it_ran_in_chunks(monkeypatch):
    plain = _fit(NLSQStrategy.LARGE, monkeypatch)
    assert "chunked_gls_approximation" not in plain.metadata  # 64 points: below the 1M threshold

    real = ad.NLSQWrapper._large_strategy
    monkeypatch.setattr(
        ad.NLSQWrapper,
        "_large_strategy",
        lambda self, config, loss="linear": dataclasses.replace(
            real(self, config, loss), size_threshold=1
        ),
    )
    flagged = _fit(NLSQStrategy.LARGE, monkeypatch)
    assert flagged.metadata["chunked_gls_approximation"] is True


def _allocation_run(monkeypatch, failure, enable_recovery):
    """Fail the LARGE tier with ``failure``; the STANDARD tier is the real solver."""
    wrapper = ad.NLSQWrapper(["a", "b"], enable_recovery=enable_recovery)
    monkeypatch.setattr(
        wrapper, "_build_tier_list", lambda _s: [NLSQStrategy.LARGE, NLSQStrategy.STANDARD]
    )
    calls = []
    original = ad.NLSQWrapper._call_tier

    def call_tier(self, tier, *args, **kwargs):
        calls.append(tier)
        if tier == NLSQStrategy.LARGE:
            raise failure
        return original(self, tier, *args, **kwargs)

    monkeypatch.setattr(ad.NLSQWrapper, "_call_tier", call_tier)
    result = wrapper.fit(
        _residual,
        np.array([1.5, 2.0]),
        (np.array([0.0, 0.0]), np.array([3.0, 3.0])),
        NLSQConfig(max_nfev=200),
    )
    return result, calls


@pytest.mark.parametrize("enable_recovery", [True, False])
@pytest.mark.parametrize(
    "failure",
    [MemoryError("Unable to allocate 4.00 GiB"), RuntimeError("RESOURCE_EXHAUSTED: Out of memory")],
    ids=["typed", "text"],
)
def test_an_allocation_failure_is_neither_retried_nor_sent_to_a_denser_tier(
    monkeypatch, failure, enable_recovery
):
    result, calls = _allocation_run(monkeypatch, failure, enable_recovery)
    assert calls == [NLSQStrategy.LARGE]
    assert not result.success and "memory" in result.message.lower()


def test_another_failure_still_retries_and_escalates(monkeypatch):
    result, calls = _allocation_run(monkeypatch, RuntimeError("boom"), True)
    assert calls[-1] == NLSQStrategy.STANDARD and calls.count(NLSQStrategy.LARGE) == 3
    assert result.success
