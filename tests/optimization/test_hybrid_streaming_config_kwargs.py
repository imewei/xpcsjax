"""Every setting passed to nlsq's ``HybridStreamingConfig`` must be a real field.

The streaming tests replace the class with a fake that accepts anything, so an
argument removed upstream (``warmup_lr_*`` in nlsq 0.8.2) only failed in a real fit.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from nlsq import HybridStreamingConfig

import xpcsjax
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
