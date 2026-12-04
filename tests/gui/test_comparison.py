"""Plain (no Qt) unit tests for xpcsjax.gui.comparison.format_comparison.

Extracted from ComparisonView.show_runs (tests/gui/test_project_panel.py
still exercises it end-to-end through the QPlainTextEdit widget); these
tests pin the same behavior without needing a QApplication/qtbot.
"""

from xpcsjax.gui.comparison import format_comparison
from xpcsjax.gui.result_loader import ResultSummary, load_result_summary


def _summary(chi2):
    return ResultSummary(
        result_dir=".",
        success=True,
        convergence_status="converged",
        chi_squared=chi2,
        reduced_chi_squared=chi2,
        quality_flag="good",
        parameters={"D0": 100.0 + chi2},
    )


def test_empty_summaries_render_empty_string():
    assert format_comparison([]) == ""


def test_shows_two_runs():
    text = format_comparison([("run A", _summary(1.0)), ("run B", _summary(2.0))])
    assert "run A" in text and "run B" in text
    assert "D0" in text
    assert "converged" in text


def test_tolerates_missing_summary():
    text = format_comparison([("run A", _summary(1.0)), ("run B", None)])
    assert "run B: no result" in text


def test_tolerates_none_chi_squared():
    """chi_squared=None (incomplete/older result) must not crash the render --
    regression for a TypeError in f"{None:.6g}"."""
    partial = ResultSummary(
        result_dir=".",
        success=False,
        convergence_status="unknown",
        chi_squared=None,
        reduced_chi_squared=None,
        quality_flag="unknown",
        parameters={},
    )
    text = format_comparison([("run A", _summary(1.0)), ("run B", partial)])
    assert "run A" in text and "run B" in text


def test_marks_differing_values_with_diff_marker():
    text = format_comparison([("run A", _summary(1.0)), ("run B", _summary(2.0))])
    # chi^2 differs (1.0 vs 2.0) -> "≠" prefix.
    assert any(line.startswith("≠") and "chi^2" in line for line in text.splitlines())


def test_nan_parameter_renders_distinct_from_absent():
    """A reported-but-non-finite parameter renders 'NaN', not the '—' sentinel
    used for a run that never reported the parameter at all."""
    diverged = ResultSummary(
        result_dir=".",
        success=False,
        convergence_status="failed",
        chi_squared=99.0,
        reduced_chi_squared=99.0,
        quality_flag="poor",
        parameters={"D0": None},  # reported, non-finite
    )
    text = format_comparison([("run A", _summary(1.0)), ("run B", diverged)])
    assert "NaN" in text
    assert "—" not in text.split("D0")[1].split("\n")[0]  # D0 row has no "absent" cell


def test_comparison_aligns_scaling_at_shared_angles(tmp_path):
    import json

    summaries = []
    for i, (angles, values) in enumerate((([0, 40], [1, 2]), ([40, 80], [2, 3]))):
        output = tmp_path / str(i)
        output.mkdir()
        payload = {
            "scaling_phi_deg": angles,
            "parameters": {f"contrast_{j}": {"value": value} for j, value in enumerate(values)},
        }
        (output / "nlsq_result.json").write_text(json.dumps(payload), encoding="utf-8")
        summaries.append((f"run {i + 1}", load_result_summary(output)))

    lines = format_comparison(summaries).splitlines()
    matching = [line for line in lines if "contrast @ 40.0°" in line]
    assert len(matching) == 1
    assert matching[0].split("°")[1].split() == ["2", "2"]
    assert any("contrast @ 0.0°" in line and "—" in line for line in lines)
    assert any("contrast @ 80.0°" in line and "—" in line for line in lines)


def test_repeated_angles_stay_separate_across_runs():
    from dataclasses import replace

    repeated = replace(
        _summary(1.0),
        parameters={"offset_0": 1.0, "offset_1": 2.0},
        scaling_phi_deg=(0.0, 0.0),
    )
    lines = format_comparison([("run 1", repeated), ("run 2", repeated)]).splitlines()
    rows = [line for line in lines if "offset_" in line]
    assert len(rows) == 4
    assert all("—" in line for line in rows)


def test_signed_zero_angles_share_a_comparison_row():
    from dataclasses import replace

    run = replace(_summary(1.0), parameters={"offset_0": 1.0}, scaling_phi_deg=(0.0,))
    other = replace(run, scaling_phi_deg=(-0.0,))
    text = format_comparison([("run 1", run), ("run 2", other)])
    rows = [line for line in text.splitlines() if "offset @" in line]
    assert len(rows) == 1
    assert "—" not in rows[0]
