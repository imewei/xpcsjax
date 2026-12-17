"""``cmaes.refinement_loss`` defaults to None, meaning "follow ``loss``" (Task 13).

The CMA-ES polish used to default to ``linear`` and silently undo a robust search. An unset
(or null) ``refinement_loss`` now resolves to the configured ``loss`` at run time; an explicit
name applies to the polish only. The shipped templates no longer pin it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from xpcsjax.optimization.nlsq.config import NLSQConfig

_TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "xpcsjax" / "config" / "templates"
_TEMPLATES = sorted(p.name for p in _TEMPLATE_DIR.glob("xpcsjax_*.yaml"))


def test_default_is_none() -> None:
    assert NLSQConfig().cmaes_refinement_loss is None
    assert NLSQConfig().validate() == []


@pytest.mark.parametrize("cmaes", [{}, {"refinement_loss": None}])
def test_unset_and_null_parse_to_none(cmaes: dict) -> None:
    assert NLSQConfig.from_dict({"cmaes": cmaes}).cmaes_refinement_loss is None


@pytest.mark.parametrize("name", ["linear", "soft_l1", "huber", "cauchy", "arctan"])
def test_explicit_name_is_kept(name: str) -> None:
    cfg = NLSQConfig.from_dict({"cmaes": {"refinement_loss": name}})
    assert cfg.cmaes_refinement_loss == name
    assert cfg.validate() == []


def test_unknown_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="loss"):
        NLSQConfig.from_dict({"cmaes": {"refinement_loss": "l2"}})


def test_validate_rejects_a_bad_name_set_on_the_object() -> None:
    cfg = NLSQConfig()
    cfg.cmaes_refinement_loss = "l2"
    assert any("cmaes_refinement_loss" in e for e in cfg.validate())


@pytest.mark.parametrize("value", [None, "linear", "huber"])
def test_serializer_round_trips(value: str | None) -> None:
    cfg = NLSQConfig.from_dict({"cmaes": {"refinement_loss": value}})
    assert cfg.to_dict()["cmaes"]["refinement_loss"] == value
    assert NLSQConfig.from_dict(cfg.to_dict()).cmaes_refinement_loss == value


@pytest.mark.parametrize("name", _TEMPLATES)
def test_shipped_templates_do_not_pin_the_refinement_loss(name: str) -> None:
    text = (_TEMPLATE_DIR / name).read_text(encoding="utf-8")
    assert "refinement_loss" not in text
    assert yaml.safe_load(text) is not None
