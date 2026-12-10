"""A24: --threads must be a positive integer on every CLI path; nothing is exported for bad values."""

import os
import subprocess
import sys

import pytest

from xpcsjax.cli.args_parser import positive_int
from xpcsjax.cli.xla_config import build_parser, configure_xla


@pytest.mark.parametrize("bad", ["0", "-2", "abc", "1.5"])
def test_positive_int_rejects(bad):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        positive_int(bad)


def test_positive_int_accepts():
    assert positive_int("8") == 8


@pytest.mark.parametrize("bad", ["0", "-2"])
def test_config_xla_parser_rejects(bad, capsys):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--threads", bad])
    assert exc.value.code == 2
    assert "positive integer" in capsys.readouterr().err


def test_configure_xla_rejects_nonpositive():
    with pytest.raises(ValueError, match="positive"):
        configure_xla(num_threads=-2)


@pytest.mark.parametrize("form", [["--threads", "-2"], ["--threads=0"]])
def test_early_bootstrap_does_not_export_bad_threads(form):
    code = (
        "import os, sys\n"
        "from xpcsjax.cli.main import _bootstrap_xla_env\n"
        f"_bootstrap_xla_env({form!r})\n"
        "print(os.environ.get('OMP_NUM_THREADS'), os.environ.get('MKL_NUM_THREADS'))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in {"OMP_NUM_THREADS", "MKL_NUM_THREADS"}}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.stdout.strip().endswith("None None"), out.stdout + out.stderr


def test_early_bootstrap_still_exports_valid_threads():
    code = (
        "import os\n"
        "from xpcsjax.cli.main import _bootstrap_xla_env\n"
        "_bootstrap_xla_env(['--threads', '3'])\n"
        "print(os.environ.get('OMP_NUM_THREADS'))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in {"OMP_NUM_THREADS", "MKL_NUM_THREADS"}}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.stdout.strip().endswith("3"), out.stdout + out.stderr


def test_early_bootstrap_explicit_threads_beats_inherited_env():
    code = (
        "import os\n"
        "from xpcsjax.cli.main import _bootstrap_xla_env\n"
        "_bootstrap_xla_env(['--threads', '3'])\n"
        "print(os.environ.get('OMP_NUM_THREADS'), os.environ.get('MKL_NUM_THREADS'))\n"
    )
    env = {**os.environ, "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.stdout.strip().endswith("3 3"), out.stdout + out.stderr
