"""NLSQAdapter._flatten_xpcs_data must not build an (N x n_phi) temporary for phi indices."""

import tracemalloc
from types import SimpleNamespace

import numpy as np

from xpcsjax.optimization.nlsq.adapter import NLSQAdapter


def test_phi_index_lookup_is_memory_light_and_correct():
    n_phi, n_t = 40, 5000
    phi = np.linspace(180.0, 0.0, n_phi)  # unsorted on purpose
    t = np.tile(np.arange(n_t, dtype=np.float64), n_phi)
    data = SimpleNamespace(t1=t, t2=t, phi=phi, g2=np.ones(n_phi * n_t))
    adapter = NLSQAdapter()
    tracemalloc.start()
    xdata, _, n = adapter._flatten_xpcs_data(data)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert n == n_phi
    expected = np.repeat(np.searchsorted(np.sort(phi), phi), n_t)
    np.testing.assert_array_equal(xdata[:, 2], expected)
    # an (N, n_phi) float64 temporary would be N*n_phi*8 = 64 MB here
    assert peak < 16e6
