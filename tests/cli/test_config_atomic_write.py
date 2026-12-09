"""A49/A50: config writers are atomic; validate_config_file reports undecodable files."""

import builtins
import os
import stat
from pathlib import Path
from unittest.mock import patch

import pytest

from xpcsjax.cli.config_template import generate_config, validate_config_file

_real_open = builtins.open


class _FailingWriter:
    def __init__(self, handle):
        self.handle = handle

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.handle.close()

    def write(self, text):
        self.handle.write(text[:20])
        raise OSError("simulated disk full")


def _failing_open(directory):
    def opener(file, mode="r", *args, **kwargs):
        handle = _real_open(file, mode, *args, **kwargs)
        if Path(file).parent == directory and ("w" in mode or "x" in mode):
            return _FailingWriter(handle)
        return handle

    return opener


def test_partial_write_keeps_the_existing_config_and_leaves_no_temp(tmp_path):
    target = tmp_path / "analysis.yaml"
    original = "analysis_mode: static_isotropic\n"
    target.write_text(original, encoding="utf-8")
    with patch("builtins.open", _failing_open(tmp_path)), pytest.raises(OSError):
        generate_config("static_isotropic", target, overwrite=True)
    assert target.read_text(encoding="utf-8") == original
    assert [p.name for p in tmp_path.iterdir()] == ["analysis.yaml"]


def test_no_overwrite_keeps_the_file_untouched(tmp_path):
    target = tmp_path / "analysis.yaml"
    target.write_text("keep\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        generate_config("static_isotropic", target)
    assert target.read_text(encoding="utf-8") == "keep\n"


def test_overwrite_replaces_content_and_keeps_mode_and_symlink(tmp_path):
    real = tmp_path / "real.yaml"
    real.write_text("old\n", encoding="utf-8")
    real.chmod(0o640)
    link = tmp_path / "link.yaml"
    link.symlink_to(real)
    generate_config("static_isotropic", link, overwrite=True)
    assert link.is_symlink() and os.path.realpath(link) == str(real)
    assert "analysis_mode" in real.read_text(encoding="utf-8")
    if os.name == "posix":  # Windows has no POSIX permission bits
        assert stat.S_IMODE(real.stat().st_mode) == 0o640


def test_interactive_write_is_atomic(tmp_path, monkeypatch):
    from xpcsjax.cli import config_generator

    target = tmp_path / "analysis.yaml"
    target.write_text("old\n", encoding="utf-8")
    monkeypatch.setattr(config_generator, "interactive_builder", lambda mode: {"a": 1})
    monkeypatch.setattr(
        "sys.argv",
        ["xpcsjax-config", "--interactive", "--mode", "static_isotropic", "--output", str(target),
         "--overwrite"],
    )  # fmt: skip
    with patch("builtins.open", _failing_open(tmp_path)), pytest.raises(SystemExit):
        config_generator.main()
    assert target.read_text(encoding="utf-8") == "old\n"
    config_generator.main()
    assert target.read_text(encoding="utf-8").strip() == "a: 1"


def test_validate_config_file_reports_undecodable_file(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_bytes("analysis_mode: static_isotropic\n".encode("utf-16"))
    report = validate_config_file(path)
    assert not report.ok and any("read" in e.lower() for e in report.errors)


def test_no_overwrite_never_replaces_a_file_created_after_the_check(tmp_path, monkeypatch):
    from xpcsjax.cli import config_template

    target = tmp_path / "analysis.yaml"
    real_get = config_template.get_template_path

    def racing_get(mode):  # runs after generate_config's existence check
        target.write_text("created by another process\n", encoding="utf-8")
        return real_get(mode)

    monkeypatch.setattr(config_template, "get_template_path", racing_get)
    with pytest.raises(FileExistsError):
        generate_config("static_isotropic", target, overwrite=False)
    assert target.read_text(encoding="utf-8") == "created by another process\n"
    assert [p.name for p in tmp_path.iterdir()] == ["analysis.yaml"]


def test_no_overwrite_falls_back_to_exclusive_create_without_hard_links(tmp_path, monkeypatch):
    target = tmp_path / "analysis.yaml"
    monkeypatch.setattr(os, "link", lambda *a, **k: (_ for _ in ()).throw(OSError("no links")))
    generate_config("static_isotropic", target)
    assert "analysis_mode" in target.read_text(encoding="utf-8")
    assert [p.name for p in tmp_path.iterdir()] == ["analysis.yaml"]
    with pytest.raises(FileExistsError):
        generate_config("static_isotropic", target)


def test_fallback_open_error_does_not_unlink_a_file_it_did_not_create(tmp_path, monkeypatch):
    from xpcsjax.io.json_utils import atomic_write_text

    target = tmp_path / "analysis.yaml"
    monkeypatch.setattr(os, "link", lambda *a, **k: (_ for _ in ()).throw(OSError("no links")))

    def deny(file, mode="r", *args, **kwargs):
        if Path(file) == target:
            target.write_text(
                "someone else\n", encoding="utf-8"
            )  # appears just before our exclusive open
            raise PermissionError("denied")
        return _real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", deny)
    with pytest.raises(PermissionError):
        atomic_write_text(target, "new\n", overwrite=False)
    monkeypatch.undo()
    assert target.read_text(encoding="utf-8") == "someone else\n"
