"""JSON save/load for a workbench session (.xpcsproj). JAX-free, stdlib only."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from xpcsjax.gui.project.model import KILLED, QUEUED, RUNNING, STARTING, Dataset, FitRun, Project

_SCHEMA = "xpcsjax.project/v1"
# In-flight states have no worker after a reload; restoring them verbatim blocks Run forever.
_STALE_ON_LOAD = frozenset({QUEUED, STARTING, RUNNING})


def _rel(path: str, base: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(base))
    except ValueError:
        return str(path)  # different drive / outside the tree -> keep absolute


def _abs(stored: str, base: Path) -> str:
    """Resolve a project-relative or absolute path stored in a ``.xpcsproj``.

    ``save_project`` only ever writes a *relative* string when the original
    path resolved inside ``base`` (see ``_rel``); every other path is stored
    absolute, by design (the GUI records wherever the user's own file dialog
    pointed). So a relative string containing a ``..`` segment here is not
    something ``save_project`` ever produces itself -- it can only come from
    a hand-edited or maliciously crafted project file trying to escape
    ``base``, and is rejected rather than silently joined and opened.
    """
    if "\x00" in stored:
        raise ValueError(f"invalid path in .xpcsproj: {stored!r}")
    p = Path(stored)
    if p.is_absolute():
        return str(p)
    if ".." in stored.replace("\\", "/").split("/"):
        raise ValueError(f"path escapes project directory in .xpcsproj: {stored!r}")
    return str(base / p)


def save_project(project: Project, path: str | Path) -> None:
    """Serialize ``project`` to ``path`` as JSON (paths stored relative to the file).

    Invariant: dataset/run paths are **absolute** (the GUI stores absolute paths
    from file dialogs, and Plan-F ``add_dataset`` stores ``str(config_path)``).
    They are written relative to the project file for portability and resolved
    back against the project-file directory on load.
    """
    path = Path(path)
    # Anchor to the resolved PARENT only: os.replace() below swaps the file at `path` itself
    # (a final symlink is replaced, not followed), so the stored paths must be relative to
    # where the file will actually live.
    base = path.parent.resolve()
    payload = {
        "schema": _SCHEMA,
        "datasets": [
            {
                "dataset_id": d.dataset_id,
                "config_path": _rel(d.config_path, base),
                "label": d.label,
                "runs": [
                    {
                        "run_id": r.run_id,
                        "status": r.status,
                        "result_dir": _rel(r.result_dir, base) if r.result_dir else None,
                        "created_at": r.created_at,
                    }
                    for r in d.runs
                ],
            }
            for d in project.datasets
        ],
    }
    # Atomic write: serialize to a temp file in the SAME directory, fsync, then
    # os.replace() it into place. A crash / disk-full / FS error mid-write damages
    # only the throwaway temp — an existing .xpcsproj is never truncated, since a
    # reader sees either the complete old file or the complete new one.
    text = json.dumps(payload, indent=2)
    # Sibling temp opened with a plain open() (not mkstemp, which forces 0600) so the umask applies.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "x", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)  # don't leak the temp on any failure
        raise


def load_project(path: str | Path) -> Project:
    """Reconstruct a :class:`Project` from a ``.xpcsproj`` file.

    Run summaries are left ``None`` (re-loaded lazily from ``result_dir`` via the
    Plan-D ``load_result_summary``). Raises ``ValueError`` on a bad schema.
    """
    path = Path(path)
    base = path.resolve().parent
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))  # JSONDecodeError IS a ValueError
    except OSError as exc:
        raise ValueError(f"could not read .xpcsproj: {exc}") from exc
    schema = payload.get("schema") if isinstance(payload, dict) else None
    if schema != _SCHEMA:
        raise ValueError(f"unrecognized .xpcsproj schema: {schema!r}")

    try:
        project = Project()
        for ds in payload["datasets"]:
            dataset = Dataset(
                dataset_id=str(ds["dataset_id"]),
                config_path=_abs(str(ds["config_path"]), base),
                label=str(ds.get("label", "")),
            )
            for r in ds.get("runs", []):
                dataset.runs.append(
                    FitRun(
                        run_id=str(r["run_id"]),
                        status=KILLED if r["status"] in _STALE_ON_LOAD else str(r["status"]),
                        result_dir=_abs(str(r["result_dir"]), base)
                        if r.get("result_dir")
                        else None,
                        created_at=str(r.get("created_at", "")),
                    )
                )
            project.datasets.append(dataset)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed .xpcsproj structure: {exc}") from exc
    return project
