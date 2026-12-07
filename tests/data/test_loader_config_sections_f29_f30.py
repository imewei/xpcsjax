"""Loader config-section handling: report gating (F29) and null sections (F30)."""

from __future__ import annotations

import numpy as np
import pytest

from xpcsjax.data.xpcs_loader import XPCSDataLoader


def _synthetic_data() -> dict:
    n_t = 6
    rng = np.random.default_rng(0)
    c2 = 1.5 + 0.01 * rng.random((1, n_t, n_t))
    return {
        "c2_exp": c2,
        "t1": np.arange(n_t, dtype=np.float64),
        "t2": np.arange(n_t, dtype=np.float64),
        "wavevector_q_list": np.array([0.01]),
        "phi_angles_list": np.array([0.0]),
    }


def _config(tmp_path, **sections) -> dict:
    cfg = {
        "experimental_data": {
            "data_folder_path": str(tmp_path),
            "data_file_name": "dummy.npz",
        },
        "analyzer_parameters": {
            "dt": 0.1,
            "start_frame": 1,
            "end_frame": 6,
            "frame_step": 1,
            "time_unit": "seconds",
            "scattering": {"wavevector_q": 0.01},
        },
    }
    cfg.update(sections)
    return cfg


def _load(tmp_path, monkeypatch, cfg, *, reports: bool = False) -> dict:
    (tmp_path / "dummy.npz").touch()
    loader = XPCSDataLoader(config_dict=cfg, generate_quality_reports=reports)
    monkeypatch.setattr(loader, "_load_from_cache", lambda _p, **_kw: _synthetic_data())
    return loader.load_experimental_data()


def test_reporting_flag_off_creates_no_quality_report_dir(tmp_path, monkeypatch) -> None:
    """quality_control.reporting.generate_reports=False is honoured (F29)."""
    cfg = _config(
        tmp_path,
        quality_control={
            "enabled": True,
            "reporting": {"generate_reports": False, "export_detailed_reports": True},
        },
    )
    _load(tmp_path, monkeypatch, cfg, reports=True)
    assert not (tmp_path / "quality_reports").exists()


def test_export_flag_off_creates_no_quality_report_dir(tmp_path, monkeypatch) -> None:
    """With detailed export disabled (the default) no report directory is created."""
    cfg = _config(tmp_path, quality_control={"enabled": True})
    _load(tmp_path, monkeypatch, cfg, reports=True)
    assert not (tmp_path / "quality_reports").exists()


def test_export_flag_on_writes_quality_report(tmp_path, monkeypatch) -> None:
    cfg = _config(
        tmp_path,
        quality_control={"enabled": True, "reporting": {"export_detailed_reports": True}},
    )
    _load(tmp_path, monkeypatch, cfg, reports=True)
    assert list((tmp_path / "quality_reports").glob("*_quality_report_*.json"))


@pytest.mark.parametrize(
    "section",
    ["quality_control", "preprocessing"],
)
def test_null_config_sections_do_not_crash(tmp_path, monkeypatch, section) -> None:
    """A blank YAML section (``None``) reads as absent (F30)."""
    cfg = _config(tmp_path, **{section: None})
    data = _load(tmp_path, monkeypatch, cfg)
    assert data["c2_exp"].shape == (1, 6, 6)


_FILTERING = {"enabled": True, "q_range": {"min": 0.0, "max": 1.0}}


@pytest.mark.parametrize(
    ("sections", "expected"),
    [
        ({"data_filtering": None}, None),
        ({"data_filtering": _FILTERING, "optimization_config": None}, [0]),
        ({"data_filtering": _FILTERING, "optimization_config": {"angle_filtering": None}}, [0]),
    ],
    ids=["data_filtering", "optimization_config", "angle_filtering"],
)
def test_null_filtering_sections_read_as_absent(tmp_path, sections, expected) -> None:
    """Called directly: a cached load never reaches the filtering code."""
    (tmp_path / "dummy.npz").touch()
    loader = XPCSDataLoader(config_dict=_config(tmp_path, **sections))
    selected = loader._get_selected_indices(np.array([0.01]), np.array([0.0]))
    assert selected is None if expected is None else list(selected) == expected


def test_null_experimental_data_is_rejected_cleanly(tmp_path) -> None:
    """A null ``experimental_data`` must not die with AttributeError at init."""
    cfg = _config(tmp_path, experimental_data=None)
    try:
        XPCSDataLoader(config_dict=cfg)
    except AttributeError as e:  # pragma: no cover - the failure being tested
        pytest.fail(f"AttributeError on null experimental_data: {e}")
    except Exception:
        pass  # a clean configuration error is acceptable


def test_reporting_null_with_flat_flags_still_runs_qc_and_writes_report(
    tmp_path, monkeypatch
) -> None:
    """``reporting: null`` reads as absent; flat flags apply; QC is not disabled (F30)."""
    cfg = _config(
        tmp_path,
        quality_control={
            "enabled": True,
            "reporting": None,
            "export_detailed_reports": True,
        },
    )
    _load(tmp_path, monkeypatch, cfg, reports=True)
    assert list((tmp_path / "quality_reports").glob("*_quality_report_*.json"))


def test_nested_reporting_overrides_flat_flag(tmp_path, monkeypatch) -> None:
    cfg = _config(
        tmp_path,
        quality_control={
            "enabled": True,
            "export_detailed_reports": True,
            "reporting": {"export_detailed_reports": False},
        },
    )
    _load(tmp_path, monkeypatch, cfg, reports=True)
    assert not (tmp_path / "quality_reports").exists()
