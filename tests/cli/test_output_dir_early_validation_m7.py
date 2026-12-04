"""M7: a bad ``--output`` must fail before any fit starts, and never be created."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from xpcsjax.cli import commands
from xpcsjax.cli.config_handling import validate_output_dir
from xpcsjax.utils.path_validation import PathValidationError


def _args(output: Path | str) -> Any:
    return SimpleNamespace(
        config=None,
        verbose=False,
        quiet=False,
        output=str(output),
        plot_simulated_data=False,
        plot_experimental_data=False,
    )


def test_traversal_output_fails_before_data_load_or_fit(tmp_path, monkeypatch):
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    monkeypatch.setattr(
        commands, "load_and_merge_config", lambda *_a, **_k: SimpleNamespace(config={})
    )
    started: list[str] = []
    monkeypatch.setattr(commands, "load_and_validate_data", lambda *a, **k: started.append("load"))
    monkeypatch.setattr(commands, "run_nlsq", lambda *a, **k: started.append("fit"))

    with pytest.raises(PathValidationError, match="traversal"):
        commands.dispatch_command(_args("../escaped"))

    assert started == []
    assert not (tmp_path / "escaped").exists()


def test_validate_output_dir_rules_and_no_creation(tmp_path):
    validate_output_dir(None)
    new = tmp_path / "does" / "not" / "exist"
    validate_output_dir(new)
    assert not new.exists()
    (tmp_path / "f").write_text("x")
    with pytest.raises(PathValidationError, match="not a directory"):
        validate_output_dir(tmp_path / "f")
    with pytest.raises(PathValidationError, match="traversal"):
        validate_output_dir(tmp_path / "a" / ".." / "b")


def test_save_results_helper_never_creates_rejected_dir(tmp_path, monkeypatch):
    from xpcsjax.cli.optimization_runner import _save_results

    monkeypatch.chdir(tmp_path)
    target = Path("..") / "never_made"
    _save_results(SimpleNamespace(), SimpleNamespace(config={}), {}, target)
    assert not (tmp_path.parent / "never_made").exists()
