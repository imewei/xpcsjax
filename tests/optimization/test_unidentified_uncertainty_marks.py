"""Every output that shows or saves an uncertainty marks the unidentifiable ones."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from tests.heterodyne import test_two_component_smoke as smoke
from xpcsjax.cli.optimization_runner import _build_param_dict, _save_results
from xpcsjax.config import ConfigManager
from xpcsjax.core.heterodyne_model_stateful import HeterodyneModel
from xpcsjax.gui.result_loader import load_result_summary
from xpcsjax.optimization.nlsq import fit_nlsq
from xpcsjax.service.persist import _extract_parameters, save_results
from xpcsjax.service.plots import generate_plots

_KEY = "covariance_unidentified_parameters"
_FLAG = "uncertainty_identifiable"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _outputs(result, cfg, data, directory: Path):
    """Write every saved form of ``result`` and return the parsed files."""
    save_results(result, directory / "service", "both", cfg, None)
    _save_results(result, cfg, data, directory / "cli")
    assert generate_plots(result, data, cfg, directory / "plots") is not None
    [plot_meta] = (directory / "plots").rglob("simulation_config_fitted.json")
    return (
        _read(directory / "service" / "nlsq_result.json")["parameters"],
        _read(directory / "cli" / "parameters.json"),
        _read(plot_meta)["fit"]["parameters"],
    )


def test_a_fit_with_f0_and_f2_free_marks_them_in_every_output(tmp_path, caplog):
    config = smoke._smoke_config_dict()
    # The plot writer needs the gap; a two_component fit does not use it.
    config["analyzer_parameters"]["geometry"] = {"stator_rotor_gap": 2_000_000.0}
    (tmp_path / "marks.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    cfg = ConfigManager(str(tmp_path / "marks.yaml"))
    truth = HeterodyneModel.from_config(cfg.config)
    data = {
        "c2_exp": smoke._build_synthetic_c2(truth),
        "phi_angles_list": np.asarray(smoke._PHI_ANGLES, dtype=np.float64),
        "t1": np.asarray(truth.t),
        "t2": np.asarray(truth.t),
    }
    with caplog.at_level(logging.INFO, logger="xpcsjax.optimization.nlsq"):
        result = fit_nlsq(data, cfg)
    assert result.nlsq_diagnostics[_KEY] == ["f0", "f2"]

    messages = [record.getMessage().strip() for record in caplog.records]
    lines = {m.split(":")[0]: m for m in messages if "+/-" in m}
    assert lines["f0"].endswith("(not identifiable)")
    assert lines["f2"].endswith("(not identifiable)")
    assert not lines["D0_ref"].endswith("(not identifiable)")
    # Distinct records: after other logging tests caplog can capture one twice.
    warned = {id(r) for r in caplog.records if "not separately identifiable" in r.getMessage()}
    assert len(warned) == 1

    service, cli, plot = _outputs(result, cfg, data, tmp_path / "marked")
    for parameters in (service, cli):
        marked = {name for name, entry in parameters.items() if _FLAG in entry}
        assert marked == {"f0", "f2"}
        assert parameters["f0"][_FLAG] is False and parameters["f2"][_FLAG] is False
        assert isinstance(parameters["f0"]["uncertainty"], float)
    assert plot["unidentifiable_uncertainties"] == ["f0", "f2"]
    summary = load_result_summary(str(tmp_path / "marked" / "service"))
    assert summary.diagnostics[_KEY] == ["f0", "f2"]
    with np.load(tmp_path / "marked" / "service" / "nlsq_result.npz") as npz:
        saved = json.loads(str(npz["metadata_json"]))
    assert saved["nlsq_diagnostics"][_KEY] == ["f0", "f2"]

    del result.nlsq_diagnostics[_KEY]
    service, cli, plot = _outputs(result, cfg, data, tmp_path / "plain")
    for parameters in (service, cli):
        assert all(set(entry) == {"value", "uncertainty"} for entry in parameters.values())
    assert set(plot) == {"values", "uncertainties", "names"}


@pytest.mark.parametrize("extra", [{}, {_KEY: None}, {_KEY: "f0"}, {_KEY: []}, {_KEY: ["absent"]}])
def test_writers_without_a_usable_list_are_unchanged(extra):
    names = ["D0_ref", "f0"]
    result = SimpleNamespace(
        parameters=np.array([1.0, 0.5]),
        uncertainties=np.array([0.1, 0.02]),
        nlsq_diagnostics={"parameter_names": names, **extra},
    )
    expected = {
        "D0_ref": {"value": 1.0, "uncertainty": 0.1},
        "f0": {"value": 0.5, "uncertainty": 0.02},
    }

    assert _build_param_dict(result) == expected
    assert _extract_parameters(result, names) == expected
