"""Readers for ``nlsq_diagnostics`` keys that every consumer shares (JAX-free)."""

from __future__ import annotations

from collections.abc import Mapping


def unidentified_parameter_names(diagnostics: object) -> frozenset[str]:
    """Return the parameters whose uncertainties are not meaningful on their own.

    Reads ``covariance_unidentified_parameters``. A missing or malformed value,
    as in a result file saved by another version, gives an empty set.
    """
    if not isinstance(diagnostics, Mapping):
        return frozenset()
    listed = diagnostics.get("covariance_unidentified_parameters")
    if not isinstance(listed, (list, tuple)):
        return frozenset()
    return frozenset(str(name) for name in listed)
