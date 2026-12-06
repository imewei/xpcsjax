"""A malformed ``optimization.stratification.target_chunk_size`` takes the 100,000 default (A76).

Both raw reads (the in-fit stratification step and the >=1M stratified-LS route) must agree,
and a positive value is kept. The real route is forced by lowering its size gate.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.optimization.test_equal_bounds_large_routes import _config, base, fit_nlsq_jax
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq.config import safe_positive_int


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 7), (0, 7), (-5, 7), ("abc", 7), (float("nan"), 7), (float("inf"), 7), (250, 250),
     ("250", 250), (250.0, 250)],
)  # fmt: skip
def test_safe_positive_int(raw, expected):
    assert safe_positive_int(raw, 7) == expected


@pytest.mark.parametrize("raw", [None, 0, -5, "abc"])
def test_stratified_ls_route_survives_a_malformed_chunk_size(monkeypatch, raw):
    monkeypatch.setattr(wrapper_module, "STRATIFIED_LS_MIN_POINTS", 1)
    seen = []
    original = wrapper_module.NLSQWrapper._fit_with_stratified_least_squares

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("target_chunk_size"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "_fit_with_stratified_least_squares", spy)
    config = _config("laminar_flow", "contrast", "individual", held=False, chunk=raw)
    data = base._synthetic_data("laminar_flow", n_t=10, n_phi=3)

    result = fit_nlsq_jax(data, config, use_adapter=False)

    assert result.recovery_actions == ["stratified_least_squares_method"]
    assert np.all(np.isfinite(result.parameters))
    assert seen == [100_000]


def test_stratified_ls_route_keeps_a_positive_chunk_size(monkeypatch):
    monkeypatch.setattr(wrapper_module, "STRATIFIED_LS_MIN_POINTS", 1)
    seen = []
    original = wrapper_module.NLSQWrapper._fit_with_stratified_least_squares

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("target_chunk_size"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(wrapper_module.NLSQWrapper, "_fit_with_stratified_least_squares", spy)
    config = _config("laminar_flow", "contrast", "individual", held=False, chunk=300)
    fit_nlsq_jax(base._synthetic_data("laminar_flow", n_t=10, n_phi=3), config, use_adapter=False)
    assert seen == [300]


@pytest.mark.parametrize("raw", [None, 0, -1, "abc"])
def test_heterodyne_stratification_block_takes_the_default_for_a_bad_chunk_size(raw):
    from xpcsjax.optimization.nlsq.heterodyne_config import StratificationConfig

    block = {"stratification": {"target_chunk_size": raw}}
    assert StratificationConfig.from_optimization_block(block).target_chunk_size == 100_000
    block = {"stratification": {"target_chunk_size": 4096}}
    assert StratificationConfig.from_optimization_block(block).target_chunk_size == 4096


@pytest.mark.parametrize("raw", [None, 0, -1, "abc"])
def test_homodyne_nlsq_config_takes_the_default_for_a_bad_chunk_size(raw):
    from xpcsjax.optimization.nlsq.config import NLSQConfig

    parsed = NLSQConfig.from_dict({"stratified": {"target_chunk_size": raw}})
    assert parsed.target_chunk_size == 100_000
    assert (
        NLSQConfig.from_dict({"stratified": {"target_chunk_size": 4096}}).target_chunk_size == 4096
    )


# --- S2: ``memory_threshold_gb`` was log-only; ``memory_fraction`` is the one setting ---------


@pytest.mark.parametrize("stale", ["lots", None, 48.0])
def test_stale_memory_threshold_key_is_ignored_and_memory_fraction_routes(monkeypatch, stale):
    monkeypatch.setattr(wrapper_module, "STRATIFIED_LS_MIN_POINTS", 1)
    monkeypatch.delenv("NLSQ_MEMORY_FRACTION", raising=False)
    fractions = []
    original = wrapper_module.select_nlsq_strategy

    def spy(n_points, n_params, memory_fraction=None, **kwargs):
        fractions.append(memory_fraction)
        return original(n_points, n_params, memory_fraction, **kwargs)

    monkeypatch.setattr(wrapper_module, "select_nlsq_strategy", spy)
    config = _config("laminar_flow", "contrast", "individual", held=False)
    nlsq = config.config["optimization"]["nlsq"]
    nlsq.update({"memory_threshold_gb": stale, "memory_fraction": 0.4})
    data = base._synthetic_data("laminar_flow", n_t=10, n_phi=3)

    result = fit_nlsq_jax(data, config, use_adapter=False)

    assert result.recovery_actions == ["stratified_least_squares_method"]
    assert fractions and set(fractions) == {0.4}


def test_templates_no_longer_advertise_a_memory_threshold():
    from pathlib import Path

    import xpcsjax.config

    templates = Path(xpcsjax.config.__file__).parent / "templates"
    assert [
        p.name for p in templates.glob("*.yaml") if "memory_threshold_gb" in p.read_text(encoding="utf-8")
    ] == []


# --- A79: ``max_imbalance_ratio`` is a number or the 5.0 default ------------------------------


@pytest.mark.parametrize("raw", [None, "5.0", "abc", 5.0])
def test_public_fit_reads_a_malformed_imbalance_threshold_as_the_default(raw):
    config = _config("laminar_flow", "contrast", "individual", held=False)
    config.config["optimization"]["stratification"]["max_imbalance_ratio"] = raw
    data = base._synthetic_data("laminar_flow", n_t=10, n_phi=3)

    result = fit_nlsq_jax(data, config, use_adapter=False)

    assert result.convergence_status != "failed"
    assert np.all(np.isfinite(result.parameters))


_SWITCHES = [
    ("force_sequential_fallback", False),
    ("check_memory_safety", True),
    ("use_index_based", False),
    ("collect_diagnostics", False),
    ("log_diagnostics", False),
]
_RAW = [("false", False), ("true", True), (None, None), (False, False), (True, True)]


@pytest.mark.parametrize(("key", "default"), _SWITCHES)
@pytest.mark.parametrize(("raw", "parsed"), _RAW)
def test_stratification_switches_parse_quoted_booleans(monkeypatch, key, default, raw, parsed):
    """A quoted ``"false"`` is false, as for heterodyne; ``null`` keeps the documented default."""
    import logging

    from xpcsjax.optimization.nlsq.wrapper import NLSQWrapper

    config = _config("laminar_flow", "contrast", "individual", held=False)
    config.config["optimization"]["stratification"][key] = raw
    config.config["optimization"]["stratification"]["enabled"] = True
    data = SimpleNamespace(**base._synthetic_data("laminar_flow", n_t=10, n_phi=3))
    expected = default if parsed is None else parsed
    wrapper = NLSQWrapper()

    if key == "force_sequential_fallback":
        assert (wrapper._stratification_verdict(data, True, config)[0] == "sequential") is expected
        return

    calls = {"estimate": [], "diagnostics": 0, "report": 0}
    originals = {
        n: getattr(wrapper_module, n)
        for n in ("estimate_stratification_memory", "compute_stratification_diagnostics",
                  "format_diagnostics_report")
    }  # fmt: skip

    def estimate(n_points, **kwargs):
        calls["estimate"].append(kwargs.get("use_index_based"))
        return originals["estimate_stratification_memory"](n_points, **kwargs)

    def diagnostics(*args, **kwargs):
        calls["diagnostics"] += 1
        return originals["compute_stratification_diagnostics"](*args, **kwargs)

    def report(*args, **kwargs):
        calls["report"] += 1
        return originals["format_diagnostics_report"](*args, **kwargs)

    monkeypatch.setattr(wrapper_module, "estimate_stratification_memory", estimate)
    monkeypatch.setattr(wrapper_module, "compute_stratification_diagnostics", diagnostics)
    monkeypatch.setattr(wrapper_module, "format_diagnostics_report", report)
    if key == "log_diagnostics":  # the report is only built for collected diagnostics
        config.config["optimization"]["stratification"]["collect_diagnostics"] = True

    wrapper._apply_stratification_if_needed(data, True, config, logging.getLogger("t"))

    if key == "check_memory_safety":
        assert bool(calls["estimate"]) is expected
    elif key == "use_index_based":
        assert calls["estimate"] == [expected]
    elif key == "collect_diagnostics":
        assert bool(calls["diagnostics"]) is expected
    else:
        assert bool(calls["report"]) is expected
