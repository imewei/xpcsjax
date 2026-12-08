"""Uncommenting an optional block of a template must not raise a typo warning."""

import logging
import re
from pathlib import Path

import pytest
import yaml

import xpcsjax
from xpcsjax.config import ConfigManager

_TEMPLATES = sorted((Path(xpcsjax.__file__).parent / "config" / "templates").glob("*.yaml"))


@pytest.mark.parametrize("template", _TEMPLATES, ids=lambda p: p.stem)
def test_optional_top_level_blocks_are_known_sections(template, caplog):
    optional = re.findall(
        r"^# ([a-z0-9_]+):", template.read_text(encoding="utf-8"), flags=re.MULTILINE
    )
    # line 1 is the "# xpcsjax: <mode>" header
    optional = [name for name in optional if name != "xpcsjax"]
    assert "preprocessing" in optional
    config = yaml.safe_load(template.read_text(encoding="utf-8"))
    for name in optional:
        config.setdefault(name, {})

    with caplog.at_level(logging.WARNING):
        ConfigManager(config_override=config)

    assert "possible typo" not in caplog.text
