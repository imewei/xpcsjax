"""Cleanup utilities for xpcsjax package.

This module provides utilities to remove:
- Shell completion files
- XLA configuration files
- Activation script modifications

CLI Entry Point: xpcsjax-cleanup
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import NamedTuple

from xpcsjax.io.json_utils import atomic_write_text

logger = logging.getLogger(__name__)


class CleanupTarget(NamedTuple):
    """A file or directory to clean up."""

    path: Path
    description: str
    exists: bool


def get_venv_path() -> Path | None:
    """Resolve the active environment's root directory, if any.

    Resolution order: ``sys.prefix`` (when it differs from
    ``sys.base_prefix``), then ``VIRTUAL_ENV``, then ``CONDA_PREFIX``.

    Returns
    -------
    Path or None
        Path to the venv, or ``None`` when not in a virtual environment.
    """
    if sys.prefix != sys.base_prefix:
        return Path(sys.prefix)

    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        return Path(venv)

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        return Path(conda_prefix)

    return None


def find_cleanup_targets() -> list[CleanupTarget]:
    """Find all xpcsjax-related files that can be cleaned up.

    Probes every known install location — the XLA mode file (per-env/XDG and
    legacy ``~/.xpcsjax_xla_mode``), the per-shell completion scripts, the XLA
    config scripts, any newly-emptied parent directories, and the user-level
    bash completion directory — and records each as a :class:`CleanupTarget`
    with its existence flag.

    Returns
    -------
    list of CleanupTarget
        One entry per candidate path; inspect ``.exists`` to filter.
    """
    targets: list[CleanupTarget] = []

    # XLA mode configuration — check all possible locations
    home = Path.home()

    # New location: per-env or XDG
    from xpcsjax.post_install import get_xla_mode_path

    xla_mode_file = get_xla_mode_path()
    targets.append(
        CleanupTarget(
            path=xla_mode_file,
            description="XLA mode configuration",
            exists=xla_mode_file.exists(),
        )
    )

    # Legacy location
    legacy_xla = home / ".xpcsjax_xla_mode"
    if legacy_xla.exists():
        targets.append(
            CleanupTarget(
                path=legacy_xla,
                description="XLA mode configuration (legacy)",
                exists=True,
            )
        )

    # Virtual environment files
    venv_path = get_venv_path()
    if venv_path:
        # Bash completion
        bash_completion = venv_path / "etc" / "bash_completion.d" / "xpcsjax-completion.sh"
        targets.append(
            CleanupTarget(
                path=bash_completion,
                description="Bash completion script",
                exists=bash_completion.exists(),
            )
        )

        # Zsh completion
        zsh_completion = venv_path / "etc" / "zsh" / "xpcsjax-completion.sh"
        targets.append(
            CleanupTarget(
                path=zsh_completion,
                description="Zsh completion script",
                exists=zsh_completion.exists(),
            )
        )

        # Fish completion (user-facing CLI completions)
        fish_completion = venv_path / "share" / "fish" / "vendor_completions.d" / "xpcsjax.fish"
        targets.append(
            CleanupTarget(
                path=fish_completion,
                description="Fish completion script",
                exists=fish_completion.exists(),
            )
        )

        # XLA config scripts installed by post_install
        xla_bash = venv_path / "etc" / "xpcsjax" / "xla_config.bash"
        targets.append(
            CleanupTarget(
                path=xla_bash,
                description="XLA bash config",
                exists=xla_bash.exists(),
            )
        )

        xla_fish_etc = venv_path / "etc" / "xpcsjax" / "xla_config.fish"
        targets.append(
            CleanupTarget(
                path=xla_fish_etc,
                description="XLA fish config (etc)",
                exists=xla_fish_etc.exists(),
            )
        )

        xla_fish_vendor = venv_path / "share" / "fish" / "vendor_conf.d" / "xpcsjax-xla.fish"
        targets.append(
            CleanupTarget(
                path=xla_fish_vendor,
                description="XLA fish vendor_conf.d",
                exists=xla_fish_vendor.exists(),
            )
        )

        # Check for empty parent directories
        for completion in [
            bash_completion,
            zsh_completion,
            fish_completion,
            xla_bash,
            xla_fish_etc,
            xla_fish_vendor,
        ]:
            if completion.parent.exists() and not any(completion.parent.iterdir()):
                targets.append(
                    CleanupTarget(
                        path=completion.parent,
                        description=f"Empty directory: {completion.parent.name}",
                        exists=True,
                    )
                )

    # User-level completion directories
    local_bash = home / ".local" / "share" / "bash-completion" / "completions" / "xpcsjax"
    targets.append(
        CleanupTarget(
            path=local_bash,
            description="User bash completion",
            exists=local_bash.exists(),
        )
    )

    return targets


def cleanup_completion_files(
    dry_run: bool = False,
    verbose: bool = False,
) -> list[Path]:
    """Remove shell completion files.

    Iterates :func:`find_cleanup_targets` and deletes the existing targets whose
    description names a completion file. Individual deletion failures are logged
    (when ``verbose``) and skipped rather than raised.

    Parameters
    ----------
    dry_run
        If ``True``, report without deleting.
    verbose
        Print detailed output.

    Returns
    -------
    list of Path
        Paths that were (or, under ``dry_run``, would be) removed.
    """
    removed: list[Path] = []
    targets = find_cleanup_targets()

    for target in targets:
        if not target.exists:
            continue

        if "completion" not in target.description.lower():
            continue

        if verbose:
            action = "Would remove" if dry_run else "Removing"
            print(f"{action}: {target.path} ({target.description})")

        if not dry_run:
            try:
                if target.path.is_dir():
                    target.path.rmdir()
                else:
                    target.path.unlink()
                removed.append(target.path)
            except OSError as e:
                if verbose:
                    print(f"  Failed: {e}")
        else:
            removed.append(target.path)

    return removed


def cleanup_xla_config(
    dry_run: bool = False,
    verbose: bool = False,
) -> list[Path]:
    """Remove XLA configuration files.

    Deletes the XLA mode file (per-env/XDG and legacy), the per-env XLA config
    scripts, and the fish vendor config, de-duplicating the candidate list and
    removing any parent directory left empty afterwards. Individual deletion
    failures are logged (when ``verbose``) and skipped rather than raised.

    Parameters
    ----------
    dry_run
        If ``True``, report without deleting.
    verbose
        Print detailed output.

    Returns
    -------
    list of Path
        Paths that were (or, under ``dry_run``, would be) removed.
    """
    removed: list[Path] = []

    # Files explicitly installed by post_install.
    from xpcsjax.post_install import get_xla_mode_path

    candidate_files: list[Path] = [
        get_xla_mode_path(),
        Path.home() / ".xpcsjax_xla_mode",
    ]

    venv_path = get_venv_path()
    if venv_path:
        candidate_files.extend(
            [
                venv_path / "etc" / "xpcsjax" / "xla_config.bash",
                venv_path / "etc" / "xpcsjax" / "xla_config.fish",
                venv_path / "etc" / "xpcsjax" / "xla_mode",
                venv_path / "share" / "fish" / "vendor_conf.d" / "xpcsjax-xla.fish",
            ]
        )

    # De-duplicate while preserving order
    seen: set[Path] = set()
    ordered: list[Path] = []
    for p in candidate_files:
        if p not in seen:
            seen.add(p)
            ordered.append(p)

    for xla_file in ordered:
        if not xla_file.exists():
            continue

        if verbose:
            action = "Would remove" if dry_run else "Removing"
            print(f"{action}: {xla_file} (XLA configuration)")

        if not dry_run:
            try:
                xla_file.unlink()
                removed.append(xla_file)
                # Clean up empty parent dir
                parent = xla_file.parent
                if parent.exists() and not any(parent.iterdir()):
                    parent.rmdir()
            except OSError as e:
                if verbose:
                    print(f"  Failed: {e}")
        else:
            removed.append(xla_file)

    return removed


def _remove_xpcsjax_blocks(content: str, end_marker: str) -> str:
    """Remove xpcsjax-injected blocks from activate script content.

    Uses a line-by-line state machine instead of regex to correctly handle
    nested if/fi or if/end structures within injected blocks.

    Recognizes both the explicit BEGIN/END marker pairs and any residual
    legacy single-line headers (defensive against partial uninstalls). For
    explicit marker pairs the END marker delimits the block; legacy headers
    fall back to shell-syntax depth tracking driven by ``end_marker``.

    Parameters
    ----------
    content
        Full text of the activate script.
    end_marker
        Block terminator for the legacy depth-tracking path: ``"fi"`` for
        bash/zsh, ``"end"`` for fish.

    Returns
    -------
    str
        ``content`` with all xpcsjax-injected blocks removed.
    """
    # Each BEGIN marker pairs with the END marker of its own kind.
    _MARKER_PAIRS = {
        "# >>> xpcsjax completion >>>": "# <<< xpcsjax completion <<<",
        "# >>> xpcsjax xla_config >>>": "# <<< xpcsjax xla_config <<<",
    }
    _XPCSJAX_LEGACY_HEADERS = (
        "# xpcsjax shell completion (auto-added by xpcsjax-post-install)",
        "# xpcsjax XLA configuration (auto-added by xpcsjax-post-install)",
        "# xpcsjax XLA configuration",
    )

    lines = content.split("\n")
    result: list[str] = []
    all_markers = set(_MARKER_PAIRS) | set(_MARKER_PAIRS.values())

    def opens_block(line: str) -> bool:
        return line.startswith(("if ", "if\t")) or (
            end_marker == "end"
            and (line in ("if", "for", "while") or line.startswith(("for ", "while ")))
        )

    def legacy_block_end(start: int) -> int | None:
        """Index just past the closing shell line of a legacy block, or ``None`` if it is not one.

        The block must open on the first non-blank line after the header and close before
        any other xpcsjax marker; anything else is user content and is kept.
        """
        depth = 0
        for k in range(start, len(lines)):
            inner = lines[k].strip()
            if not inner and depth == 0:
                continue
            if inner in all_markers or inner in _XPCSJAX_LEGACY_HEADERS:
                return None
            if depth == 0 and not opens_block(inner):
                return None
            if opens_block(inner):
                depth += 1
            elif inner == end_marker or (end_marker == "fi" and inner.startswith(("fi ", "fi;"))):
                depth -= 1
                if depth <= 0:
                    return k + 1
        return None

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        end_header = _MARKER_PAIRS.get(stripped)
        if end_header is not None:
            # Search for the matching END of the same kind, but give up at the first other
            # marker (a new BEGIN or a mismatched END): the block is malformed and the lines
            # between neighbouring markers are not ours to delete.
            close = None
            for k in range(i + 1, len(lines)):
                inner = lines[k].strip()
                if inner == end_header:
                    close = k
                    break
                if inner in all_markers:
                    break
            if close is not None:
                i = close + 1
                continue
        elif stripped in _XPCSJAX_LEGACY_HEADERS:
            # Legacy single-line header: remove only when its shell block closes.
            stop = legacy_block_end(i + 1)
            if stop is not None:
                i = stop
                continue
        result.append(lines[i])
        i += 1

    return "\n".join(result)


def cleanup_xla_activation_scripts(
    dry_run: bool = False,
    verbose: bool = False,
) -> bool:
    """Remove xpcsjax-injected blocks from the venv activation scripts.

    Rewrites ``bin/activate`` and ``bin/activate.fish`` (when they contain
    ``xpcsjax``) via :func:`_remove_xpcsjax_blocks`. No-ops when not in a
    virtual environment. Despite the name, this strips both the completion and
    XLA activation blocks.

    Parameters
    ----------
    dry_run
        If ``True``, report without modifying files.
    verbose
        Print detailed output.

    Returns
    -------
    bool
        ``True`` if any script was (or, under ``dry_run``, would be) modified.
    """
    modified = False
    venv_path = get_venv_path()

    if not venv_path:
        return False

    # (script_name, end_marker) pairs
    scripts = [
        ("activate", "fi"),
        ("activate.fish", "end"),
    ]

    for script_name, end_marker in scripts:
        script_path = venv_path / "bin" / script_name
        if not script_path.exists():
            continue

        content = script_path.read_text(encoding="utf-8")
        if "xpcsjax" not in content:
            continue

        new_content = _remove_xpcsjax_blocks(content, end_marker)
        if new_content == content:
            if "# >>> xpcsjax " in content:
                logger.warning(
                    "%s has an xpcsjax BEGIN marker without a matching END marker; "
                    "it was left unchanged. Remove the block by hand.",
                    script_path,
                )
            continue
        if verbose:
            action = "Would modify" if dry_run else "Modifying"
            print(f"{action}: {script_path} (removing xpcsjax config)")
        if dry_run:
            modified = True
            continue
        try:
            # Publish atomically: an interrupted rewrite must never leave a truncated script.
            atomic_write_text(script_path, new_content)
            modified = True
        except OSError as e:
            if verbose:
                print(f"  Failed: {e}")

    return modified


def show_dry_run(verbose: bool = True) -> None:
    """Show what would be removed without actually removing anything.

    Args:
        verbose: Print detailed output.
    """
    print("Dry run - showing what would be removed:")
    print("-" * 50)

    targets = find_cleanup_targets()
    existing = [t for t in targets if t.exists]

    if not existing:
        print("No xpcsjax files found to clean up.")
        return

    for target in existing:
        print(f"  {target.path}")
        if verbose:
            print(f"    ({target.description})")

    # Check activation scripts
    venv_path = get_venv_path()
    if venv_path:
        activate = venv_path / "bin" / "activate"
        if activate.exists() and "xpcsjax" in activate.read_text(encoding="utf-8"):
            print(f"  {activate} (would modify)")
            if verbose:
                print("    (remove xpcsjax configuration block)")

        fish_activate = venv_path / "bin" / "activate.fish"
        if fish_activate.exists() and "xpcsjax" in fish_activate.read_text(encoding="utf-8"):
            print(f"  {fish_activate} (would modify)")
            if verbose:
                print("    (remove xpcsjax configuration block)")


def interactive_cleanup() -> None:
    """Run interactive cleanup process."""
    print("=" * 60)
    print("xpcsjax Cleanup")
    print("=" * 60)
    print()

    targets = find_cleanup_targets()
    existing = [t for t in targets if t.exists]

    if not existing:
        print("No xpcsjax files found to clean up.")
        return

    print("The following files were found:")
    for target in existing:
        print(f"  - {target.path}")
        print(f"    ({target.description})")
    print()

    # Check activation scripts
    venv_path = get_venv_path()
    has_activation_mods = False
    if venv_path:
        activate = venv_path / "bin" / "activate"
        if activate.exists() and "xpcsjax" in activate.read_text(encoding="utf-8"):
            print(f"  - {activate} contains xpcsjax configuration")
            has_activation_mods = True
        fish_activate = venv_path / "bin" / "activate.fish"
        if fish_activate.exists() and "xpcsjax" in fish_activate.read_text(encoding="utf-8"):
            print(f"  - {fish_activate} contains xpcsjax configuration")
            has_activation_mods = True

    print()
    response = input("Remove all xpcsjax files? [y/N]: ").strip().lower()

    if response != "y":
        print("Cleanup cancelled.")
        return

    # Perform cleanup
    print("\nCleaning up...")

    removed = cleanup_completion_files(verbose=True)
    removed.extend(cleanup_xla_config(verbose=True))

    if has_activation_mods:
        cleanup_xla_activation_scripts(verbose=True)

    print()
    print(f"Removed {len(removed)} file(s).")
    print("Cleanup complete!")


def build_parser() -> argparse.ArgumentParser:
    """Build the xpcsjax-cleanup argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser for the ``xpcsjax-cleanup`` console script.
    """
    parser = argparse.ArgumentParser(
        description="Clean up xpcsjax installation files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  xpcsjax-cleanup                  # Interactive cleanup
  xpcsjax-cleanup --dry-run        # Show what would be removed
  xpcsjax-cleanup --force          # Remove without confirmation
""",
    )
    parser.add_argument(
        "--dry-run",
        "-n",
        action="store_true",
        help="Show what would be removed without removing",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Remove without confirmation",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Interactive cleanup (default)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for xpcsjax-cleanup."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        show_dry_run(args.verbose)
        return 0

    if args.force:
        # Non-interactive removal
        removed = cleanup_completion_files(verbose=args.verbose)
        removed.extend(cleanup_xla_config(verbose=args.verbose))
        cleanup_xla_activation_scripts(verbose=args.verbose)

        if args.verbose:
            print(f"\nRemoved {len(removed)} file(s).")
        return 0

    # Default: interactive mode
    interactive_cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
