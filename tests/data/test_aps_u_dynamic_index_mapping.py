"""APS-U (q, phi) labels must go through ``xpcs/qmap/dynamic_index_mapping``.

``processed_bins[position]`` is a 1-based *dynamic bin* number, not a position on
the full (q, phi) grid. The grid cell of dynamic bin ``b`` is
``dynamic_index_mapping[b - 1]`` (a 0-based flat index, C order, ``n_phi`` fastest),
so a sparse partition (some grid cells empty) puts the matrices on other cells than
``b - 1`` would. pyXpcsViewer reads it the same way (``dynamic_index_mapping[qbin - 1]``).
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from tests._instrument import loader_settings
from xpcsjax.data.xpcs_loader import XPCSDataFormatError, XPCSDataLoader

_Q = np.array([0.01, 0.02])
_PHI = np.array([0.0, 60.0, 120.0])
_N_T = 4


def _write(path, *, processed_bins, mapping, n_matrices=None) -> None:
    """2 q x 3 phi grid; matrix ``k`` (c2_{k+1:05d}) carries c2[0, 1] == k + 1."""
    n_matrices = len(processed_bins) if n_matrices is None else n_matrices
    with h5py.File(path, "w") as f:
        f.create_dataset("xpcs/twotime/processed_bins", data=np.asarray(processed_bins))
        f.create_dataset("xpcs/qmap/dynamic_v_list_dim0", data=_Q)
        f.create_dataset("xpcs/qmap/dynamic_v_list_dim1", data=_PHI)
        if mapping is not None:
            f.create_dataset("xpcs/qmap/dynamic_index_mapping", data=np.asarray(mapping))
        grp = f.create_group("xpcs/twotime/correlation_map")
        for k in range(n_matrices):
            half = np.zeros((_N_T, _N_T))
            half[0, 1] = k + 1
            grp.create_dataset(f"c2_{k + 1:05d}", data=half)


def _load(path, q: float) -> dict:
    loader = XPCSDataLoader.__new__(XPCSDataLoader)
    loader.settings = loader_settings(q=q, dt=0.1, start_frame=1, end_frame=_N_T)
    loader.config = {}
    return loader._load_aps_u_format(str(path))


def test_sparse_partition_labels_follow_dynamic_index_mapping(tmp_path):
    """Dynamic bins 1..3 sit on grid cells 2, 4, 5 = (0.01, 120), (0.02, 60), (0.02, 120)."""
    path = tmp_path / "sparse.h5"
    _write(path, processed_bins=[1, 2, 3], mapping=[2, 4, 5])
    result = _load(path, q=0.02)
    np.testing.assert_allclose(result["wavevector_q_list"], [0.02, 0.02])
    np.testing.assert_allclose(result["phi_angles_list"], [60.0, 120.0])
    # the matrices stay paired with their own labels (c2_00002, c2_00003)
    assert [float(m[0, 1]) for m in result["c2_exp"]] == [2.0, 3.0]


def test_first_cell_is_not_assumed_for_a_sparse_partition(tmp_path):
    """Bin 1 is (0.01, 120 deg), not the grid origin (0.01, 0 deg) a direct reading gives."""
    path = tmp_path / "sparse_first.h5"
    _write(path, processed_bins=[1, 2, 3], mapping=[2, 4, 5])
    result = _load(path, q=0.01)
    np.testing.assert_allclose(result["wavevector_q_list"], [0.01])
    np.testing.assert_allclose(result["phi_angles_list"], [120.0])


def test_identity_mapping_matches_a_file_without_one(tmp_path):
    """A dense partition (mapping == arange) reads exactly as a file with no mapping."""
    dense, legacy = tmp_path / "dense.h5", tmp_path / "legacy.h5"
    _write(dense, processed_bins=[1, 2, 3, 4, 5, 6], mapping=np.arange(6))
    _write(legacy, processed_bins=[1, 2, 3, 4, 5, 6], mapping=None)
    a, b = _load(dense, q=0.02), _load(legacy, q=0.02)
    np.testing.assert_array_equal(a["phi_angles_list"], b["phi_angles_list"])
    np.testing.assert_array_equal(a["wavevector_q_list"], b["wavevector_q_list"])
    np.testing.assert_array_equal(a["c2_exp"], b["c2_exp"])
    np.testing.assert_allclose(a["phi_angles_list"], _PHI)


@pytest.mark.parametrize(
    "mapping",
    [
        [2, 4, 6],  # grid cell 6 does not exist (2 x 3 grid)
        [2, -1, 5],  # negative cell
        [2, 4],  # no entry for dynamic bin 3
        [[2, 4, 5]],  # not one-dimensional
        [2.0, 4.5, 5.0],  # not integer valued
    ],
)
def test_inconsistent_mapping_raises_instead_of_mislabelling(tmp_path, mapping):
    path = tmp_path / "bad.h5"
    _write(path, processed_bins=[1, 2, 3], mapping=mapping)
    with pytest.raises(XPCSDataFormatError, match="dynamic_index_mapping"):
        _load(path, q=0.02)
