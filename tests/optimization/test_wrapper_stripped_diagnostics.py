"""Held/fixed parameters stripped from the solver vector must not corrupt
diagnostics labels/bounds (audit finding 3)."""

import pytest

from xpcsjax.config import ConfigManager
from xpcsjax.optimization.nlsq.core import fit_nlsq_jax

from .test_fixed_parameters_integration import _config, _synthetic_data

pytestmark = [
    pytest.mark.filterwarnings("ignore:Ill-conditioned Jacobian:UserWarning"),
    pytest.mark.filterwarnings("ignore:Could not compute SVD for condition number:UserWarning"),
]

_FIXED = 37.5


def _fit(nlsq_extra):
    cm = ConfigManager(
        config_override=_config(
            "static_isotropic",
            fixed_parameters={"D_offset": _FIXED},
            extra_top={"optimization": {"nlsq": nlsq_extra}},
        )
    )
    return fit_nlsq_jax(_synthetic_data("static_isotropic"), cm)


def test_final_diagnostics_labels_match_full_vector():
    result = _fit({"diagnostics": {"enable": True}})
    diag = result.nlsq_diagnostics
    final = diag["final_jacobian_norms"]
    initial = diag["initial_jacobian_norms"]
    assert list(final) == list(initial)
    assert list(diag["parameter_status"]) == list(initial)
    assert "D_offset" in diag["parameter_status"]


def test_adapter_warns_when_shear_transforms_are_dropped(caplog):
    cm = ConfigManager(
        config_override=_config(
            "static_isotropic",
            extra_top={
                "optimization": {"nlsq": {"shear_transforms": {"enable_gamma_dot_log": True}}}
            },
        )
    )
    with caplog.at_level("WARNING"):
        fit_nlsq_jax(_synthetic_data("static_isotropic"), cm, use_adapter=True)
    assert any(
        "does not support" in r.message and "shear_transforms" in r.message for r in caplog.records
    )
