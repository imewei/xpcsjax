"""A62: activation-script cleanup removes only complete, matching xpcsjax blocks, atomically."""

from unittest.mock import patch

import pytest

from xpcsjax import uninstall_scripts as uninstall

_XLA_OPEN, _XLA_CLOSE = "# >>> xpcsjax xla_config >>>", "# <<< xpcsjax xla_config <<<"
_COMP_OPEN, _COMP_CLOSE = "# >>> xpcsjax completion >>>", "# <<< xpcsjax completion <<<"


def test_matching_pairs_are_removed_completely():
    text = f"A=1\n{_XLA_OPEN}\n: x\n{_XLA_CLOSE}\nB=2\n{_COMP_OPEN}\n: c\n{_COMP_CLOSE}\nC=3\n"
    assert uninstall._remove_xpcsjax_blocks(text, "fi") == "A=1\nB=2\nC=3\n"


@pytest.mark.parametrize(
    "text",
    [
        f"export BEFORE=1\n{_XLA_OPEN}\nexport AFTER=2\n",  # no END at all
        f"export BEFORE=1\n{_XLA_OPEN}\nexport AFTER=2\n{_COMP_CLOSE}\nexport FINAL=3\n",  # wrong kind
    ],
)
def test_unmatched_marker_keeps_every_unrelated_line(text):
    assert uninstall._remove_xpcsjax_blocks(text, "fi") == text


def test_crossed_kinds_are_left_untouched():
    text = f"{_XLA_OPEN}\n{_COMP_CLOSE}\nkeep\n{_XLA_CLOSE}\ntail\n"
    assert uninstall._remove_xpcsjax_blocks(text, "fi") == text


def test_interrupted_rewrite_leaves_the_original_script_intact(tmp_path):
    original = f"export BEFORE=1\n{_XLA_OPEN}\n: xpcsjax hook\n{_XLA_CLOSE}\nexport AFTER=2\n"
    activate = tmp_path / "bin" / "activate"
    activate.parent.mkdir()
    activate.write_text(original, encoding="utf-8")

    def failing(path, text, **kw):
        raise OSError("simulated full disk")

    with patch.object(uninstall, "get_venv_path", return_value=tmp_path):
        with patch.object(uninstall, "atomic_write_text", failing):
            assert uninstall.cleanup_xla_activation_scripts() is False
        assert activate.read_text() == original
        assert uninstall.cleanup_xla_activation_scripts() is True
    assert activate.read_text() == "export BEFORE=1\nexport AFTER=2\n"


def test_dry_run_reports_only_what_a_real_run_would_change(tmp_path):
    activate = tmp_path / "bin" / "activate"
    activate.parent.mkdir()
    activate.write_text(f"xpcsjax is mentioned\n{_XLA_OPEN}\nunrelated\n", encoding="utf-8")
    with patch.object(uninstall, "get_venv_path", return_value=tmp_path):
        assert uninstall.cleanup_xla_activation_scripts(dry_run=True) is False
        assert uninstall.cleanup_xla_activation_scripts() is False


def test_failure_at_publication_leaves_original_and_no_stray_temp_file(tmp_path):
    original = f"export BEFORE=1\n{_XLA_OPEN}\n: xpcsjax hook\n{_XLA_CLOSE}\nexport AFTER=2\n"
    activate = tmp_path / "bin" / "activate"
    activate.parent.mkdir()
    activate.write_text(original, encoding="utf-8")

    def interrupted(*args, **kwargs):
        raise OSError("simulated interruption while publishing")

    with patch.object(uninstall, "get_venv_path", return_value=tmp_path):
        with patch("os.replace", interrupted):
            assert uninstall.cleanup_xla_activation_scripts() is False
    assert activate.read_text() == original
    assert [p.name for p in activate.parent.iterdir()] == ["activate"]


_LEGACY = "# xpcsjax XLA configuration"


def test_valid_legacy_block_with_nested_shell_is_removed():
    text = f"A=1\n{_LEGACY}\nif [ -n x ]; then\n  if true; then\n    :\n  fi\nfi\nB=2\n"
    assert uninstall._remove_xpcsjax_blocks(text, "fi") == "A=1\nB=2\n"
    fish = f"A=1\n{_LEGACY}\nif set -q X\n  for i in 1\n  end\nend\nB=2\n"
    assert uninstall._remove_xpcsjax_blocks(fish, "end") == "A=1\nB=2\n"


@pytest.mark.parametrize("end_marker", ["fi", "end"])
def test_unclosed_legacy_header_preserves_every_line(end_marker):
    text = f"A=1\n{_LEGACY}\nexport KEEP=1\nexport FOOTER=2\n"
    assert uninstall._remove_xpcsjax_blocks(text, end_marker) == text


def test_search_for_close_stops_at_a_neighbouring_marker():
    text = f"{_XLA_OPEN}\nuser content\n{_COMP_OPEN}\n: c\n{_COMP_CLOSE}\ntail\n"
    # The XLA block never closes before the next marker: its neighbour is removed, user lines stay.
    assert uninstall._remove_xpcsjax_blocks(text, "fi") == f"{_XLA_OPEN}\nuser content\ntail\n"
    text = f"{_XLA_OPEN}\nuser\n{_XLA_OPEN}\n: x\n{_XLA_CLOSE}\nfooter\n"
    assert uninstall._remove_xpcsjax_blocks(text, "fi") == f"{_XLA_OPEN}\nuser\nfooter\n"


def test_legacy_header_followed_by_user_code_keeps_it():
    text = f"{_LEGACY}\nexport USER_VALUE=2\nif true; then\n  :\nfi\nB=2\n"
    assert uninstall._remove_xpcsjax_blocks(text, "fi") == text


def test_legacy_block_abandoned_when_another_marker_appears_before_closure():
    text = f"{_LEGACY}\nif true; then\n{_COMP_OPEN}\n: c\n{_COMP_CLOSE}\nB=2\n"
    assert uninstall._remove_xpcsjax_blocks(text, "fi") == f"{_LEGACY}\nif true; then\nB=2\n"


def test_unmatched_begin_marker_is_reported_not_silently_skipped(tmp_path, caplog):
    activate = tmp_path / "bin" / "activate"
    activate.parent.mkdir()
    text = f"xpcsjax is mentioned\n{_XLA_OPEN}\nunrelated\n"
    activate.write_text(text, encoding="utf-8")
    with patch.object(uninstall, "get_venv_path", return_value=tmp_path):
        with caplog.at_level("WARNING", logger="xpcsjax.uninstall_scripts"):
            assert uninstall.cleanup_xla_activation_scripts() is False
    assert "without a matching END marker" in caplog.text
    assert activate.read_text() == text
