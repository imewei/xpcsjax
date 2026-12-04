"""APS-old C2 matrices must pair with dqlist/dphilist by numeric key order.

h5py lists bare-integer keys alphabetically ("1","10","11","12","2",...), so a
file with more than 9 matrices was silently mispaired.
"""

from __future__ import annotations

import h5py
import numpy as np

from tests._instrument import loader_settings
from xpcsjax.data.xpcs_loader import XPCSDataLoader
from xpcsjax.utils.hdf5_keys import aps_old_c2_keys

N_ROWS = 12


def _write_file(path, n_t: int = 4) -> np.ndarray:
    phis = np.linspace(0.0, 110.0, N_ROWS)
    with h5py.File(path, "w") as f:
        f.create_dataset("xpcs/dqlist", data=np.full((1, N_ROWS), 0.0054))
        f.create_dataset("xpcs/dphilist", data=phis[np.newaxis, :])
        grp = f.create_group("exchange/C2T_all")
        for i in range(N_ROWS):  # matrix i is the constant (i + 1)
            grp.create_dataset(str(i + 1), data=np.full((n_t, n_t), float(i + 1)))
    return phis


def test_helper_sorts_digit_keys_numerically_and_keeps_other_order():
    assert aps_old_c2_keys(["1", "10", "2"]) == ["1", "2", "10"]
    assert aps_old_c2_keys(["c2_00002", "c2_00001"]) == ["c2_00002", "c2_00001"]
    assert aps_old_c2_keys([]) == []


def test_aps_old_loader_pairs_each_phi_with_its_own_matrix(tmp_path):
    path = tmp_path / "aps_old_12.h5"
    phis = _write_file(path)
    loader = XPCSDataLoader.__new__(XPCSDataLoader)
    loader.settings = loader_settings(q=0.0054, dt=0.1, start_frame=1, end_frame=4)
    loader.config = {}
    loader.load_degradations = []

    out = loader._load_aps_old_format(str(path))

    c2 = np.asarray(out["c2_exp"])
    got_phi = np.asarray(out["phi_angles_list"])
    assert c2.shape[0] == N_ROWS
    for row, phi in zip(c2, got_phi, strict=True):
        expected = float(np.argmin(np.abs(phis - phi)) + 1)
        # Reconstructed full matrix = half + half.T with halved diagonal -> 2*v off-diagonal.
        assert row[0, 1] == 2.0 * expected


def test_gui_preview_picks_numerically_ordered_matrix(tmp_path):
    from xpcsjax.gui.data_inspect import read_c2_preview

    path = tmp_path / "aps_old_12_preview.h5"
    _write_file(path)
    img = read_c2_preview(path, "", data_type="aps_old", phi_index=1, max_dim=32)
    assert img is not None
    assert img[0, 1] == 2.0 * 2.0  # phi_index 1 -> matrix "2", not "10"
