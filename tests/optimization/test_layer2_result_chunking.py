"""The layer-2 result step does not cut rows without ``chunk_sizes`` into angle-poor chunks (#115)."""

import logging
import types

import numpy as np
import pytest

from tests.optimization import test_observed_row_count as observed
from xpcsjax.optimization.nlsq import wrapper as wrapper_module
from xpcsjax.optimization.nlsq import wrapper_stratified_route
from xpcsjax.optimization.nlsq.strategies.residual import create_stratified_residual_function

_PHYSICS = ["D0", "alpha", "D_offset", "gamma_dot_t0", "beta", "gamma_dot_t_offset", "phi0"]


def _layer2(monkeypatch, target_chunk_size):
    """The real layer-2 route on 300 phi-ordered rows (100 per angle) without chunk_sizes."""
    real = observed._config

    def config(mode, extra_top=None):
        extra_top["optimization"]["stratification"] = {"target_chunk_size": target_chunk_size}
        return real(mode, extra_top=extra_top)

    monkeypatch.setattr(observed, "_config", config)
    seen = {}
    real_make = wrapper_stratified_route.create_stratified_residual_function

    def make(*args, **kwargs):
        seen["residuals"] = real_make(*args, **kwargs)
        return seen["residuals"]

    monkeypatch.setattr(wrapper_stratified_route, "create_stratified_residual_function", make)
    result = observed._fit(monkeypatch, "layer2", observed._masked_sigma(), n_tile=1)
    return result, seen


def test_rows_whose_sequential_slices_miss_an_angle_give_the_full_batch_residuals(monkeypatch):
    # 64-row slices of phi-ordered rows: the first holds angle 0 only.
    sliced, seen = _layer2(monkeypatch, target_chunk_size=64)
    whole, _ = _layer2(monkeypatch, target_chunk_size=100_000)

    assert sliced.convergence_status == whole.convergence_status
    np.testing.assert_allclose(sliced.parameters, whole.parameters, rtol=1e-12)
    np.testing.assert_allclose(sliced.chi_squared, whole.chi_squared, rtol=1e-12)
    # The residual function the result step built holds every row once, in row order.
    assert seen["residuals"].n_total_points == 300


def test_the_result_says_which_chunking_it_used(monkeypatch):
    result, _ = _layer2(monkeypatch, target_chunk_size=64)

    assert result.streaming_diagnostics["result_step_chunking"] == "single_chunk"


def _rows(with_sizes):
    n_phi, n_t = 3, 4
    phi, t1, t2 = (a.ravel() for a in np.meshgrid(np.arange(n_phi) * 30.0, *[np.arange(n_t)] * 2))
    data = types.SimpleNamespace(
        phi_flat=phi, t1_flat=t1, t2_flat=t2, g2_flat=np.ones(phi.size), sigma=None, q=0.01, L=1.0
    )
    if with_sizes:
        data.chunk_sizes = [phi.size]
    return data


@pytest.mark.parametrize(("with_sizes", "label"), [(True, "stratified"), (False, "single_chunk")])
def test_result_step_chunks_reuse_the_stratification_when_it_is_known(with_sizes, label):
    wrapper = wrapper_module.NLSQWrapper()

    chunked, used = wrapper_stratified_route._result_step_chunks(wrapper, _rows(with_sizes), 7)

    assert used == label
    assert sum(len(c.g2) for c in chunked.chunks) == 48
    create_stratified_residual_function(
        chunked, True, _PHYSICS, logger=logging.getLogger(__name__), validate=False
    )
