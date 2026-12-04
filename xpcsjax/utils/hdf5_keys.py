"""Stdlib-only HDF5 key ordering shared by the data loader and the JAX-free GUI."""

from __future__ import annotations

from collections.abc import Iterable


def aps_old_c2_keys(keys: Iterable[str]) -> list[str]:
    """Return APS-old C2 group keys in positional (dqlist/dphilist) order.

    h5py lists keys alphabetically unless the file was written with
    ``track_order=True``, so bare-integer keys ``"1".."12"`` come back as
    ``['1', '10', '11', '12', '2', ...]``. When every key is a digit string
    they are sorted numerically; otherwise the given order is kept (a no-op
    for zero-padded or ``track_order=True`` files).

    Parameters
    ----------
    keys : Iterable[str]
        Member names of ``exchange/C2T_all``.

    Returns
    -------
    list[str]
        Keys in the order that pairs with ``dqlist``/``dphilist`` indices.
    """
    out = list(keys)
    if out and all(k.isdigit() for k in out):
        out.sort(key=int)
    return out
