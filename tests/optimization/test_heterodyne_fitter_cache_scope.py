"""A69: a per-fit residual closure must not be kept alive by the fitter cache."""

import gc
import weakref

import numpy as np

from xpcsjax.optimization.nlsq import heterodyne_adapter as ad


class _Scope:
    """A weak-referenceable stand-in for a residual closure holding a dataset."""

    def __init__(self):
        self.data = np.zeros(1_000_000)


def test_scoped_fitters_do_not_pin_their_closures():
    ad.clear_model_cache()
    refs = []
    for _ in range(8):
        scope = _Scope()
        refs.append(weakref.ref(scope))
        fitter, hit = ad.get_or_create_fitter(n_data=10, n_params=2, callable_scope=scope)
        assert hit is False and fitter is not None
        del scope, fitter
    gc.collect()
    assert all(r() is None for r in refs)
    assert ad.get_cache_stats() == {"hits": 0, "misses": 0, "size": 0}


def test_unscoped_cache_api_still_shares_fitters():
    ad.clear_model_cache()
    first, hit1 = ad.get_or_create_fitter(n_data=10, n_params=2)
    second, hit2 = ad.get_or_create_fitter(n_data=10, n_params=2)
    assert (hit1, hit2) == (False, True) and first is second
    ad.clear_model_cache()
