"""A42/A43: public g2 entries reject a mismatched t2 and an unusable dt instead of ignoring them."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xpcsjax.config.parameter_registry import AnalysisMode
from xpcsjax.core.jax_backend import compute_g2_scaled
from xpcsjax.core.models import create_model
from xpcsjax.optimization.exceptions import NLSQTimeAxisError

PARAMS = jnp.array([100.0, 0.0, 10.0])
PHI = jnp.array([0.0])
Q, L = 0.01, 2e6


def _g2(t1, t2, dt=0.1):
    return compute_g2_scaled(PARAMS, t1, t2, PHI, Q, L, 0.5, 1.0, dt)


def test_matching_axes_still_work_and_decay():
    t = jnp.array([0.0, 0.1, 0.2])
    out = np.asarray(_g2(t, t))
    assert out.shape == (1, 3, 3) and np.isfinite(out).all()


def test_different_t2_is_rejected_for_vectors_and_grids():
    t1, t2 = jnp.array([0.1, 0.2, 0.3]), jnp.array([0.4, 0.5, 0.6])
    with pytest.raises(NLSQTimeAxisError):
        _g2(t1, t2)
    g1, g2 = jnp.meshgrid(t1, t2, indexing="ij")
    with pytest.raises(NLSQTimeAxisError):
        _g2(g1, g2)


def test_unequal_lengths_and_single_vs_multi_point_axes_are_rejected():
    with pytest.raises(NLSQTimeAxisError):
        _g2(jnp.array([0.1, 0.2, 0.3]), jnp.array([0.1, 0.2]))
    with pytest.raises(NLSQTimeAxisError):
        _g2(jnp.array([0.1, 0.2, 0.3]), jnp.array([0.1]))
    with pytest.raises(NLSQTimeAxisError):
        _g2(jnp.array([0.1]), jnp.array([0.1, 0.2, 0.3]))


def test_same_length_shifted_axis_is_rejected():
    t = jnp.array([0.1, 0.2, 0.3])
    with pytest.raises(NLSQTimeAxisError):
        _g2(t, t + 0.05)


def test_single_point_mismatch_is_rejected_here_but_kept_in_nlsq_kernel():
    # jax_backend ignores t2 even for one point (1.5 either way), so it is rejected;
    # the NLSQ kernel genuinely evaluates a single t1 != t2 point and is unchanged.
    from xpcsjax.core.physics_nlsq import compute_g2_scaled as nlsq_g2

    with pytest.raises(NLSQTimeAxisError):
        _g2(jnp.array([0.5]), jnp.array([2.0]))
    out = np.asarray(nlsq_g2(PARAMS, jnp.array([0.5]), jnp.array([2.0]), PHI, Q, L, 0.5, 1.0, 0.1))
    assert out.ravel()[0] < 1.5


@pytest.mark.parametrize("dt", [0.0, -0.1, float("nan"), float("inf"), "x"])
def test_unusable_dt_raises_value_error_on_every_public_entry(dt):
    t = jnp.array([0.0, 0.1, 0.2])
    with pytest.raises(ValueError):
        _g2(t, t, dt)
    model = create_model(AnalysisMode.STATIC_ISOTROPIC)
    with pytest.raises(ValueError):
        model.compute_g2(PARAMS, t, t, PHI, Q, L, 0.5, 1.0, dt)
    data = jnp.ones((1, 3, 3))
    with pytest.raises(ValueError):
        model.compute_chi_squared(PARAMS, data, data, t, t, PHI, Q, L, 0.5, 1.0, dt)


def test_combined_model_keeps_type_error_for_none_dt():
    t = jnp.array([0.0, 0.1, 0.2])
    model = create_model(AnalysisMode.STATIC_ISOTROPIC)
    with pytest.raises(TypeError):
        model.compute_g2(PARAMS, t, t, PHI, Q, L, 0.5, 1.0, None)


def test_combined_model_chi_squared_rejects_different_t2():
    model = create_model(AnalysisMode.STATIC_ISOTROPIC)
    data = jnp.ones((1, 3, 3))
    with pytest.raises(NLSQTimeAxisError):
        model.compute_chi_squared(
            PARAMS,
            data,
            data,
            jnp.array([0.1, 0.2, 0.3]),
            jnp.array([0.4, 0.5, 0.6]),
            PHI,
            Q,
            L,
            0.5,
            1.0,
            0.1,
        )


def test_traced_calls_are_unaffected():
    t = jnp.array([0.0, 0.1, 0.2])
    jitted = jax.jit(lambda p, a, b, d: compute_g2_scaled(p, a, b, PHI, Q, L, 0.5, 1.0, d))
    assert np.isfinite(np.asarray(jitted(PARAMS, t, t, 0.1))).all()
    batched = jax.vmap(lambda ph: compute_g2_scaled(PARAMS, t, t, ph[None], Q, L, 0.5, 1.0, 0.1))
    assert batched(jnp.array([0.0, 30.0])).shape[0] == 2


def test_backend_compute_chi_squared_rejects_bad_inputs_and_keeps_autodiff():
    from xpcsjax.core.jax_backend import compute_chi_squared, gradient_chi2

    t = jnp.array([0.0, 0.1, 0.2])
    data = jnp.ones((1, 3, 3))
    args = (data, data, t, t, PHI, Q, L, 0.5, 1.0, 0.1)
    assert np.isfinite(float(compute_chi_squared(PARAMS, *args)))
    with pytest.raises(NLSQTimeAxisError):
        compute_chi_squared(PARAMS, data, data, t, t + 1.0, PHI, Q, L, 0.5, 1.0, 0.1)
    with pytest.raises(ValueError):
        compute_chi_squared(PARAMS, data, data, t, t, PHI, Q, L, 0.5, 1.0, 0.0)
    grad = gradient_chi2(PARAMS, *args)
    assert grad.shape == PARAMS.shape and np.isfinite(np.asarray(grad)).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dt": 0.1, "q": 10**400},
        {"dt": 10**400, "q": 0.01},
        {"dt": 0.1, "q": 1e200},  # q**2 overflows
        {"dt": 1e308, "q": 0.01},  # time endpoint overflows
        {"dt": 0.1, "q": 0.01, "t_start": float("inf")},
        {"dt": 0.1, "q": 0.01, "phi_angle": float("nan")},
    ],
)
def test_heterodyne_create_physics_factors_rejects_unrepresentable_inputs(kwargs):
    from xpcsjax.core.heterodyne_physics_factors import create_physics_factors

    with pytest.raises(ValueError):
        create_physics_factors(4, **kwargs)


def test_heterodyne_create_physics_factors_valid_inputs_unchanged():
    from xpcsjax.core.heterodyne_physics_factors import create_physics_factors

    f = create_physics_factors(4, 0.1, 0.01, phi_angle=30.0, t_start=0.5)
    assert f.q_squared == 0.01 * 0.01 and f.dt == 0.1 and f.phi_angle == 30.0
    assert [round(float(x), 12) for x in f.t] == [0.5, 0.6, 0.7, 0.8]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_times": 8, "dt": 1e38, "q": 0.01, "t_start": -3e38},
        {"n_times": 8, "dt": 1e38, "q": 0.01, "t_start": 3e38},
        {"n_times": 4, "dt": 1e-50, "q": 0.01},  # underflows to 0 in float32
        {"n_times": 4, "dt": 1e-40, "q": 0.01},  # denormal in float32, flushed to 0 by JAX CPU
        {"n_times": 4, "dt": 0.1, "q": 1e-20},  # q**2 denormal in float32
        {"n_times": 4, "dt": 0.1, "q": 1e30},  # q**2 overflows float32
    ],
)
def test_heterodyne_create_physics_factors_rejects_float32_unrepresentable_grids(kwargs):
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        f"""
        import os
        os.environ["JAX_ENABLE_X64"] = "0"
        from xpcsjax.core.heterodyne_physics_factors import create_physics_factors
        try:
            create_physics_factors(**{kwargs!r})
        except ValueError:
            raise SystemExit(0)
        raise SystemExit("accepted a grid that is not finite in float32")
        """
    )
    env = {k: v for k, v in __import__("os").environ.items() if k != "JAX_ENABLE_X64"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-400:] + done.stdout[-200:]
