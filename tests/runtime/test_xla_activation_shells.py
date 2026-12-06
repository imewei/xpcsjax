"""A11/A25/A26: XLA activation scripts across bash, zsh -u and fish, and the Python validator."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from xpcsjax.post_install import _install_xla_bash_activation, _validate_xla_mode

# The shell and activate-script tests are POSIX-only (Windows `bash` is the WSL stub); the
# pure-Python mode validator runs everywhere.
posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX shell activation scripts; Windows `bash` is the WSL stub"
)

ACT = Path(__file__).resolve().parents[2] / "xpcsjax/runtime/shell/activation"
BASH_SCRIPT = ACT / "xla_config.bash"
FISH_SCRIPT = ACT / "xla_config.fish"


def _env(prefix: Path) -> dict:
    env = {**os.environ, "VIRTUAL_ENV": str(prefix), "HOME": str(prefix)}
    for key in ("XLA_FLAGS", "XPCSJAX_PRESERVE_XLA_FLAGS", "CONDA_PREFIX"):
        env.pop(key, None)
    return env


def _prefix(tmp_path: Path, mode: str | None) -> Path:
    mode_dir = tmp_path / "etc/xpcsjax"
    mode_dir.mkdir(parents=True)
    if mode is not None:
        (mode_dir / "xla_mode").write_text(mode + "\n")
    return tmp_path


def _flags_bash(prefix: Path, *args: str) -> str:
    cmd = f'source "{BASH_SCRIPT}" {" ".join(args)}; printf "%s" "$XLA_FLAGS"'
    return subprocess.run(
        ["bash", "-c", cmd], env=_env(prefix), text=True, capture_output=True, check=True
    ).stdout


@pytest.mark.parametrize("mode", ["0", "00", "-3", "4x"])
@posix_only
def test_bash_invalid_persisted_mode_falls_back_to_auto(tmp_path, mode):
    prefix = _prefix(tmp_path, mode)
    flags = _flags_bash(prefix)
    count = int(flags.split("device_count=")[1])
    assert count >= 1


@posix_only
def test_bash_zero_explicit_mode_is_rejected_and_not_persisted(tmp_path):
    prefix = _prefix(tmp_path, "nlsq")
    result = subprocess.run(
        ["bash", "-c", f'source "{BASH_SCRIPT}" 0'],
        env=_env(prefix),
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert (prefix / "etc/xpcsjax/xla_mode").read_text().strip() == "nlsq"


@posix_only
def test_bash_positive_count_still_works(tmp_path):
    prefix = _prefix(tmp_path, "6")
    assert _flags_bash(prefix).endswith("device_count=6")


@pytest.mark.skipif(shutil.which("zsh") is None, reason="zsh not installed")
@posix_only
def test_zsh_nounset_sourcing_does_not_abort(tmp_path):
    prefix = _prefix(tmp_path, "nlsq")
    result = subprocess.run(
        ["zsh", "-f", "-u", "-c", f'source "{BASH_SCRIPT}"; print -r -- "$XLA_FLAGS"'],
        env=_env(prefix),
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "device_count=1" in result.stdout


@posix_only
def test_bash_direct_execution_does_nothing(tmp_path):
    prefix = _prefix(tmp_path, "nlsq")
    result = subprocess.run(
        ["bash", str(BASH_SCRIPT)], env=_env(prefix), text=True, capture_output=True
    )
    assert result.returncode == 0 and result.stdout == ""


@pytest.mark.skipif(shutil.which("fish") is None, reason="fish not installed")
@pytest.mark.parametrize("mode", ["0", "-3"])
@posix_only
def test_fish_invalid_persisted_mode_falls_back_to_auto(tmp_path, mode):
    prefix = _prefix(tmp_path, mode)
    out = subprocess.run(
        ["fish", "-c", f'source "{FISH_SCRIPT}"; printf "%s" "$XLA_FLAGS"'],
        env=_env(prefix),
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    assert int(out.split("device_count=")[1]) >= 1


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("0", "auto"),
        ("-2", "auto"),
        ("08", "08"),
        ("000", "auto"),
        ("8", "8"),
        (" NLSQ ", "nlsq"),
        ("auto", "auto"),
    ],
)
def test_python_validator_matches_shell_rule(mode, expected):
    assert _validate_xla_mode(mode) == expected


def _install_block(tmp_path: Path):
    activate = tmp_path / "bin/activate"
    activate.parent.mkdir()
    activate.write_text("# venv\n")
    assert _install_xla_bash_activation(tmp_path, verbose=False)
    return activate


@posix_only
def test_generated_hook_passes_explicit_empty_argument(tmp_path):
    activate = _install_block(tmp_path)
    assert 'xla_config.bash" ""' in activate.read_text()


@posix_only
def test_hook_does_not_inherit_callers_positional_parameter(tmp_path):
    prefix = _prefix(tmp_path, "nlsq")
    activate = _install_block(prefix)
    (prefix / "etc/xpcsjax/xla_config.bash").symlink_to(BASH_SCRIPT)
    result = subprocess.run(
        [
            "bash",
            "-c",
            'rm() { return 0; }; source "$2"; printf "%s" "$XLA_FLAGS"',
            "audit",
            "2",
            str(activate),
        ],
        env=_env(prefix),
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.endswith("device_count=1")
    assert (prefix / "etc/xpcsjax/xla_mode").read_text().strip() == "nlsq"


@posix_only
def test_existing_marker_block_gets_only_the_source_line_updated(tmp_path):
    from xpcsjax.post_install import XLA_BEGIN_MARKER, XLA_END_MARKER

    activate = tmp_path / "bin/activate"
    activate.parent.mkdir()
    script = "${VIRTUAL_ENV:-${CONDA_PREFIX}}/etc/xpcsjax/xla_config.bash"
    old = (
        f'before\n{XLA_BEGIN_MARKER}\nif [ -f "{script}" ]; then\n    source "{script}"\nfi\n'
        f'{XLA_END_MARKER}\nafter source "{script}"\n'
    )
    activate.write_text(old)
    assert _install_xla_bash_activation(tmp_path, verbose=False)
    new = activate.read_text()
    assert f'    source "{script}" ""\n' in new
    assert new.startswith("before\n") and new.endswith(f'after source "{script}"\n')
    assert _install_xla_bash_activation(tmp_path, verbose=False) and activate.read_text() == new


@posix_only
def test_zero_padded_positive_count_still_accepted(tmp_path):
    prefix = _prefix(tmp_path, "04")
    assert int(_flags_bash(prefix).split("device_count=")[1]) == 4


@posix_only
def test_migration_keeps_mode_and_original_on_failure(tmp_path, monkeypatch):
    import stat

    from xpcsjax import post_install
    from xpcsjax.post_install import XLA_BEGIN_MARKER, XLA_END_MARKER

    activate = tmp_path / "bin/activate"
    activate.parent.mkdir()
    script = "${VIRTUAL_ENV:-${CONDA_PREFIX}}/etc/xpcsjax/xla_config.bash"
    old = f'{XLA_BEGIN_MARKER}\nif [ -f "{script}" ]; then\n    source "{script}"\nfi\n{XLA_END_MARKER}\n'
    activate.write_text(old)
    activate.chmod(0o640)
    monkeypatch.setattr(
        post_install.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk"))
    )
    assert not post_install._install_xla_bash_activation(tmp_path, verbose=False)  # reports failure
    assert activate.read_text() == old  # failure leaves the original untouched
    assert not [p for p in activate.parent.iterdir() if p != activate]  # no temp file left
    monkeypatch.undo()
    assert post_install._install_xla_bash_activation(tmp_path, verbose=False)
    assert '""' in activate.read_text()
    assert stat.S_IMODE(activate.stat().st_mode) == 0o640


@posix_only
def test_cleanup_unlink_failure_does_not_mask_false(tmp_path, monkeypatch):
    from pathlib import Path

    from xpcsjax import post_install

    target = tmp_path / "activate"
    target.write_text("x")
    monkeypatch.setattr(
        post_install.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk"))
    )
    monkeypatch.setattr(
        Path, "unlink", lambda *a, **k: (_ for _ in ()).throw(PermissionError("busy"))
    )
    assert post_install._replace_text_atomically(target, "y") is False
    assert target.read_text() == "x"
