"""JSON utility functions for xpcsjax I/O operations.

This module provides helper functions for JSON serialization of numpy arrays
and other complex objects.
"""

import datetime
import math
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np

# Arrays larger than this element count should NOT be embedded in JSON dicts.
# XPCS c2 arrays can be 100s MB; passing them to json_safe causes OOM and
# generates uselessly large files.  Callers should save large arrays as NPZ.
_JSON_ARRAY_SIZE_LIMIT = 1_000


def sibling_tmp_path(path: Path) -> Path:
    """Return a unique staging path next to ``path`` for an atomic write.

    Open it with ``open(tmp, "x"/"xb")`` (not ``mkstemp``/``NamedTemporaryFile``,
    which create the file ``0600``) so the process umask applies to the result
    that ``os.replace`` then moves over ``path``. The pid + uuid name keeps
    concurrent writers to one directory from colliding.
    """
    path = Path(path)
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def atomic_write_text(path: Path, text: str, *, overwrite: bool = True) -> None:
    """Publish ``text`` at ``path`` through a sibling temp file, never leaving a partial file.

    With ``overwrite=True`` the temp file replaces ``path`` via ``os.replace``; an existing
    file keeps its permission bits and a symlink at ``path`` is followed (its target is
    replaced, the link kept). With ``overwrite=False`` the temp file is hard-linked into
    place, which fails with ``FileExistsError`` if another writer created ``path`` first, so a
    concurrent creator is never overwritten. Where hard links are unsupported the file is
    instead created exclusively (``open(..., "x")``): a caught write failure removes the
    partial file, but that path cannot publish atomically (a reader may see the file while it
    is being written, and a crash mid-write leaves it partial). A failed write leaves any
    existing file untouched and no temp file behind.
    """
    target = Path(os.path.realpath(path))
    tmp = sibling_tmp_path(target)
    try:
        with open(tmp, "x", encoding="utf-8") as handle:
            handle.write(text)
        if overwrite:
            if target.exists():
                shutil.copymode(target, tmp)
            os.replace(tmp, target)
            return
        try:
            os.link(tmp, target)  # atomic, and raises FileExistsError if target exists
        except FileExistsError:
            raise
        except OSError:  # hard links unsupported here: exclusive create, then write
            # Opened outside the cleanup below: an error before the file exists (e.g.
            # PermissionError, FileExistsError) must never unlink a file we did not create.
            handle = open(target, "x", encoding="utf-8")
            try:
                with handle:
                    handle.write(text)
            except BaseException:
                target.unlink(missing_ok=True)  # the partial file this call created
                raise
    finally:
        tmp.unlink(missing_ok=True)


def _sanitize_float(v: float) -> float | None:
    """Convert non-finite floats to JSON-safe representations.

    JSON spec does not support NaN, Inf, or -Inf. Both are converted to
    ``None`` -- a single convention shared with ``service.persist``, so a
    diverged fit reads the same (``null``) whether it was written by the CLI
    or the GUI worker. (A prior version encoded +-inf as the strings
    "Infinity"/"-Infinity", which is not a JSON number and disagreed with
    persist's None convention for the same case.)
    """
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def json_safe(value: Any) -> Any:
    """Recursively convert numpy arrays and special types to JSON-safe types.

    Parameters
    ----------
    value : Any
        Value to convert (can be nested dict, list, numpy array, etc.)

    Returns
    -------
    Any
        JSON-serializable version of the input

    Examples
    --------
    >>> json_safe(np.array([1, 2, 3]))
    [1, 2, 3]
    >>> json_safe({"arr": np.array([1.0, 2.0]), "val": np.float64(3.14)})
    {'arr': [1.0, 2.0], 'val': 3.14}
    """
    if isinstance(value, dict):
        # Coerce numpy scalar keys (e.g. np.int64) to native Python types —
        # json.dump accepts int/float/bool/None/str keys but raises TypeError
        # on numpy scalar keys, which are not any of those types.
        return {
            (k.item() if isinstance(k, (np.integer, np.floating, np.bool_)) else k): json_safe(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        # Same OOM guard as the ndarray branch below: a plain list/tuple/set can
        # arrive already-`.tolist()`'d (e.g. from an upstream caller), which
        # would otherwise bypass the size limit entirely. Sets are accepted so
        # callers (e.g. service.persist) don't need to convert to list first.
        if len(value) > _JSON_ARRAY_SIZE_LIMIT:
            raise ValueError(
                f"List/tuple/set with {len(value)} elements is too large to embed "
                f"in JSON (limit {_JSON_ARRAY_SIZE_LIMIT}). Save large arrays as "
                f"NPZ instead."
            )
        return [json_safe(v) for v in value]
    if hasattr(value, "size") and hasattr(value, "tolist") and not np.isscalar(value):
        # Covers np.ndarray and other array-likes (e.g. jax.Array) alike —
        # both expose .size/.tolist() and fail np.isscalar(), so a dedicated
        # np.ndarray branch ahead of this one would be pure duplication.
        # Recurse through tolist() result to sanitize any NaN/Inf floats.
        size = value.size
        if size > _JSON_ARRAY_SIZE_LIMIT:
            raise ValueError(
                f"Array with {size} elements is too large to embed in JSON "
                f"(limit {_JSON_ARRAY_SIZE_LIMIT}). Save large arrays as NPZ instead."
            )
        return json_safe(value.tolist())
    if isinstance(value, np.integer):
        return value.item()
    if isinstance(value, np.floating):
        # float(), not .item(): item() keeps np.longdouble a NumPy scalar json cannot encode.
        return _sanitize_float(float(value))
    if isinstance(value, np.complexfloating):
        # complex64/clongdouble are not `complex` subclasses and tolist() returns the same scalar.
        return {
            "real": _sanitize_float(float(value.real)),
            "imag": _sanitize_float(float(value.imag)),
        }
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return _sanitize_float(value)
    if isinstance(value, complex):
        # Complex numbers are not JSON-serializable; split into real/imag pair.
        return {"real": _sanitize_float(value.real), "imag": _sanitize_float(value.imag)}
    if isinstance(value, (Path, datetime.datetime, datetime.date)):
        return str(value)
    if hasattr(value, "tolist"):
        # Recurse through json_safe so that custom array-like objects whose
        # tolist() returns floats containing NaN/Inf are properly sanitized.
        return json_safe(value.tolist())
    return value


def json_serializer(obj: Any) -> Any:
    """JSON serializer for numpy arrays and other objects.

    Use as the `default` argument to json.dump/dumps.

    NOTE: Python's json encoder handles float/int/bool/str/list/dict natively
    and never calls `default` for those types. This function therefore only
    handles numpy scalars, numpy arrays, and truly unknown types. Always
    pre-sanitize dicts with json_safe() before json.dump() so that plain Python
    float NaN/Inf values are converted before the encoder sees them.

    Parameters
    ----------
    obj : Any
        Object to serialize

    Returns
    -------
    Any
        JSON-serializable version of the object

    Raises
    ------
    TypeError
        If object cannot be serialized (will be converted to string)

    Examples
    --------
    >>> import json
    >>> json.dumps({"arr": np.array([1, 2, 3])}, default=json_serializer)
    '{"arr": [1, 2, 3]}'
    """
    if isinstance(obj, np.ndarray):
        # Pass the ndarray itself (not obj.tolist()) so json_safe's own
        # _JSON_ARRAY_SIZE_LIMIT guard runs — calling tolist() first would
        # convert to a plain list before json_safe ever sees it as an array,
        # silently bypassing the OOM guard this module exists to enforce.
        return json_safe(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return _sanitize_float(v)
    if isinstance(obj, float):
        # Reached only when called directly — not via json.dump default= path
        # (the encoder handles float natively). Sanitize defensively.
        return _sanitize_float(obj)
    if isinstance(obj, int):
        # Plain int is natively handled by the encoder; if reached directly,
        # return as-is rather than converting to str().
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, complex):
        return {"real": _sanitize_float(obj.real), "imag": _sanitize_float(obj.imag)}
    if hasattr(obj, "tolist"):
        # Same sanitization for other array-like objects (e.g. jax.Array) —
        # pass obj itself so json_safe's array-like size guard applies.
        return json_safe(obj)
    return str(obj)
