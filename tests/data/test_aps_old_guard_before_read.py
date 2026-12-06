"""A39: the APS-old unfiltered selective read bounds allocation from metadata before reading data."""

from unittest.mock import patch

import h5py
import pytest

from tests.data.test_aps_u_selective_read_d7 import _bare_loader, _write_multi_bin_aps_old_file
from xpcsjax.data import xpcs_loader


def test_size_guard_fires_before_any_correlation_array_is_read(tmp_path):
    path = tmp_path / "old.h5"
    _write_multi_bin_aps_old_file(path, n_q=1, n_phi=1, n_t=4)
    read = h5py.Dataset.__getitem__
    seen: list[str] = []

    def observe(dataset, index):
        if index == () and dataset.name.startswith("/exchange/C2T_all/"):
            seen.append(dataset.name)
        return read(dataset, index)

    with (
        patch.object(xpcs_loader, "MAX_CORRELATION_FRAMES", 3),
        patch.object(h5py.Dataset, "__getitem__", observe),
        pytest.raises(xpcs_loader.XPCSDataFormatError),
    ):
        xpcs_loader_loader = _bare_loader({})
        xpcs_loader_loader._load_aps_old_format(str(path))
    assert seen == []


def test_valid_selective_read_unchanged(tmp_path):
    path = tmp_path / "old.h5"
    _write_multi_bin_aps_old_file(path, n_q=1, n_phi=1, n_t=4)
    out = _bare_loader({})._load_aps_old_format(str(path))
    assert out["c2_exp"].shape[-1] == 4
