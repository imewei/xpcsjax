"""Heterodyne stratified data adapter for hybrid-streaming Phase 2.

Converts ``(n_phi, n_t, n_t)`` two-time correlation matrices + phi angles
into the flat stratified layout that :func:`create_stratified_chunks` consumes.

Field names mirror the homodyne ``StratifiedData`` contract exactly so that
the same chunker (``create_stratified_chunks``) works unchanged with the
heterodyne residual function.

The heterodyne two-time matrix ``C2[i, j]`` is the off-diagonal correlation
at times ``(t[i], t[j])``.  Diagonal entries (``i == j``) are autocorrelation
artefacts and are excluded from the fit, matching the homodyne convention in
``StratifiedResidualFunction._diag_mask``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from xpcsjax.core.heterodyne_model_stateful import HeterodyneModel


@dataclass
class HeterodyneStratifiedData:
    """Flat stratified data layout for heterodyne XPCS.

    Field names are ground-truth from ``create_stratified_chunks``:
    ``phi_flat``, ``t1_flat``, ``t2_flat``, ``g2_flat``, ``sigma``,
    ``q``, ``L``, ``dt``, ``chunk_sizes``.

    Attributes
    ----------
    phi_flat : np.ndarray
        Flattened phi labels for every ``(t1, t2)`` pair, shape ``(N_total,)``.
    t1_flat : np.ndarray
        Flattened t1 values, shape ``(N_total,)``.
    t2_flat : np.ndarray
        Flattened t2 values, shape ``(N_total,)``.
    g2_flat : np.ndarray
        Flattened observed C2 values, shape ``(N_total,)``.
    sigma : np.ndarray or None
        Uncertainty array — stored as a 3-D ``(n_phi, n_t, n_t)`` array for
        compatibility with the ``StratifiedResidualFunction`` interface, which
        expects a 3-D sigma. ``None`` sentinel when ``weights=None`` (unweighted);
        the engine treats ``None`` as unit sigma without materialising the dense
        array.
    q : float
        Scattering wavevector magnitude.
    L : float
        Path-length placeholder (``0.0`` — not used by the heterodyne kernel,
        but required by ``create_stratified_chunks``).
    dt : float
        Time step.
    chunk_sizes : list of int
        Number of flat points per angle slab. Each slab is one
        angle × n_t × n_t off-diagonal points.
    n_phi : int
        Number of phi angles.
    n_t : int
        Number of time points.
    angle_indices : list of int
        Per-angle mapping ``chunk index -> angle index`` (identity with the phi
        index here).
    phi_raw : np.ndarray or None
        Input-order phi, one value per ``sigma`` row. Consumers that gather sigma
        by a sorted-phi index use it to reorder (see
        ``data_prep.sigma_in_sorted_phi_order``); ``None`` means identity order.
    """

    phi_flat: np.ndarray
    t1_flat: np.ndarray
    t2_flat: np.ndarray
    g2_flat: np.ndarray
    sigma: np.ndarray | None  # shape (n_phi, n_t, n_t), or None sentinel if unweighted
    q: float
    L: float
    dt: float
    chunk_sizes: list[int]
    n_phi: int
    n_t: int

    # per-angle mapping: chunk index → angle index (same as phi index here)
    angle_indices: list[int] = field(default_factory=list)
    # Input-order phi, one per sigma row. Consumers that gather sigma by a
    # sorted-phi index need it (data_prep.sigma_in_sorted_phi_order).
    phi_raw: np.ndarray | None = None


def build_heterodyne_stratified_data(
    model: HeterodyneModel,
    c2: np.ndarray,
    phi: np.ndarray,
    weights: np.ndarray | None = None,
) -> HeterodyneStratifiedData:
    """Build a :class:`HeterodyneStratifiedData` from model + raw C2 data.

    Flattens the per-angle two-time matrices into the contiguous slab layout
    that :func:`create_stratified_chunks` consumes, syncing ``model.t`` to the
    data time axis and deriving per-angle uncertainties from optional weights.

    Parameters
    ----------
    model : HeterodyneModel
        Configured model — provides ``t``, ``q``, ``dt``. ``model.t`` is synced
        to the data time axis here if its length does not match ``c2``.
    c2 : np.ndarray
        Observed two-time correlation matrices. Accepted shapes:

        * ``(n_phi, n_t, n_t)`` — multi-angle (standard)
        * ``(n_t, n_t)`` — single angle; a leading axis is added.
    phi : np.ndarray
        Phi angles in degrees, shape ``(n_phi,)``.
    weights : np.ndarray, optional
        Inverse-variance weights, same shape as ``c2`` (broadcastable). ``None``
        yields uniform ``sigma = 1``; otherwise ``sigma = 1 / sqrt(weight)``.
        Non-positive weights give ``sigma = inf`` so those pixels contribute zero
        residual (the in-memory kernel masks zero-weight pixels the same way).

    Returns
    -------
    HeterodyneStratifiedData
        Flat stratified data ready for ``create_stratified_chunks``.

    Raises
    ------
    ValueError
        On shape mismatch between ``c2``, ``phi``, and ``model.t``.

    Examples
    --------
    >>> data = build_heterodyne_stratified_data(model, c2, phi)
    >>> chunks = create_stratified_chunks(data)  # doctest: +SKIP
    """
    # ------------------------------------------------------------------ #
    # 1. Normalise c2 to (n_phi, n_t, n_t)                               #
    # ------------------------------------------------------------------ #
    c2_arr = np.asarray(c2, dtype=np.float64)
    if c2_arr.ndim == 2:
        c2_arr = c2_arr[np.newaxis, ...]  # (1, n_t, n_t)

    if c2_arr.ndim != 3:
        raise ValueError(f"c2 must be 2-D or 3-D, got shape {c2.shape}")

    n_phi_data, n_t_data, n_t2 = c2_arr.shape
    if n_t_data != n_t2:
        raise ValueError(f"c2 must be square in the time dimensions, got ({n_t_data}, {n_t2})")

    phi_arr = np.asarray(phi, dtype=np.float64).ravel()
    if phi_arr.shape[0] != n_phi_data:
        raise ValueError(f"phi length ({phi_arr.shape[0]}) must match c2 first dim ({n_phi_data})")

    # ------------------------------------------------------------------ #
    # 2. Sync model time axis if necessary                                #
    # ------------------------------------------------------------------ #
    t_model = np.asarray(model.t, dtype=np.float64)
    if len(t_model) != n_t_data:
        model.sync_time_axis(np.arange(1, n_t_data + 1, dtype=np.float64) * model.dt)
        t_model = np.asarray(model.t, dtype=np.float64)

    n_phi = n_phi_data
    n_t = n_t_data

    # ------------------------------------------------------------------ #
    # 3. Build sigma (uncertainty) array                                  #
    # ------------------------------------------------------------------ #
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim == 2:
            w_arr = w_arr[np.newaxis, ...]
        # Broadcast to (n_phi, n_t, n_t)
        w_arr = np.broadcast_to(w_arr, (n_phi, n_t, n_t)).copy()
        # sigma = 1/sqrt(weight); a non-positive or non-finite weight -> inf so the
        # pixel's residual is 0 (a mask, not an observation).
        with np.errstate(divide="ignore", invalid="ignore"):
            sigma = np.where(np.isfinite(w_arr) & (w_arr > 0), 1.0 / np.sqrt(w_arr), np.inf)
    else:
        # Unweighted: None sentinel instead of a dense (n_phi, n_t, n_t) ones
        # array. create_stratified_chunks forwards None unchanged; the engine and
        # the streaming consumer both treat None as unit sigma.
        sigma = None

    # ------------------------------------------------------------------ #
    # 4. Flatten angle by angle into per-slab arrays                      #
    # ------------------------------------------------------------------ #
    # For each angle we flatten the full n_t × n_t grid (including diagonal).
    # The diagonal is handled by the residual function via _diag_mask, which
    # zeros residuals where t1_index == t2_index.  We follow the same
    # convention as homodyne: include ALL pairs in the flat arrays.
    chunk_sizes: list[int] = []
    angle_indices: list[int] = []

    phi_slabs: list[np.ndarray] = []
    t1_slabs: list[np.ndarray] = []
    t2_slabs: list[np.ndarray] = []
    g2_slabs: list[np.ndarray] = []

    # Pre-build the t1/t2 grid (same for every angle)
    t1_grid, t2_grid = np.meshgrid(t_model, t_model, indexing="ij")  # (n_t, n_t)
    t1_flat_angle = t1_grid.ravel()
    t2_flat_angle = t2_grid.ravel()
    slab_size = n_t * n_t

    for angle_idx in range(n_phi):
        phi_val = phi_arr[angle_idx]
        g2_slab = c2_arr[angle_idx].ravel()  # (n_t*n_t,)
        phi_slab = np.full(slab_size, phi_val, dtype=np.float64)

        phi_slabs.append(phi_slab)
        t1_slabs.append(t1_flat_angle.copy())
        t2_slabs.append(t2_flat_angle.copy())
        g2_slabs.append(g2_slab)

        chunk_sizes.append(slab_size)
        angle_indices.append(angle_idx)

    phi_flat = np.concatenate(phi_slabs)
    t1_flat = np.concatenate(t1_slabs)
    t2_flat = np.concatenate(t2_slabs)
    g2_flat = np.concatenate(g2_slabs)

    return HeterodyneStratifiedData(
        phi_flat=phi_flat,
        t1_flat=t1_flat,
        t2_flat=t2_flat,
        g2_flat=g2_flat,
        sigma=sigma,
        q=float(model.q),
        L=0.0,  # not used by heterodyne kernel; required by create_stratified_chunks
        dt=float(model.dt),
        chunk_sizes=chunk_sizes,
        n_phi=n_phi,
        n_t=n_t,
        angle_indices=angle_indices,
        phi_raw=phi_arr.copy(),
    )
