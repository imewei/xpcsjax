"""Every setting passed to nlsq's ``HybridStreamingConfig`` must be a real field.

The streaming tests replace the class with a fake that accepts anything, so an
argument removed upstream (``warmup_lr_*`` in nlsq 0.8.2) only failed in a real fit.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st
from nlsq import HybridStreamingConfig

import xpcsjax
from xpcsjax.optimization.nlsq.config import NLSQConfig
from xpcsjax.optimization.nlsq.strategies.heterodyne_hybrid_streaming import (
    _build_hybrid_streaming_config,
)


def test_explicit_keywords_are_fields_of_the_installed_class() -> None:
    fields = set(inspect.signature(HybridStreamingConfig).parameters)
    calls = 0
    unknown = []
    for path in Path(xpcsjax.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and (
                getattr(node.func, "id", None) == "HybridStreamingConfig"
            ):
                calls += 1
                unknown += [
                    f"{path.name}:{node.lineno} {kw.arg}"
                    for kw in node.keywords
                    if kw.arg is not None and kw.arg not in fields
                ]
    assert calls >= 5  # the scan found the constructors it is meant to guard
    assert not unknown


def test_heterodyne_defaults_build_a_real_config() -> None:
    assert isinstance(_build_hybrid_streaming_config({}), HybridStreamingConfig)


_RETIRED = ["warmup_lr_refinement", "warmup_lr_careful"]
_extra_keys = st.dictionaries(
    st.sampled_from(_RETIRED) | st.text(min_size=1, max_size=12),
    st.none() | st.floats(allow_nan=True, allow_infinity=True) | st.text(max_size=5),
    max_size=6,
)


@settings(max_examples=60, deadline=None)
@given(extra=_extra_keys)
def test_retired_and_unknown_streaming_keys_never_break_the_config(extra: dict) -> None:
    """Keys nlsq has no field for are ignored, whatever their value."""
    fields = set(inspect.signature(HybridStreamingConfig).parameters)
    extra = {k: v for k, v in extra.items() if k not in fields}  # real fields have validators
    built = _build_hybrid_streaming_config(extra)
    assert isinstance(built, HybridStreamingConfig)
    assert built.chunk_size == _build_hybrid_streaming_config({}).chunk_size
    assert isinstance(NLSQConfig.from_dict({"hybrid_streaming": extra}), NLSQConfig)
