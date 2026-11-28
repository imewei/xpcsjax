"""The inspector marks uncertainties that are not identifiable on their own."""

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from xpcsjax.gui.result_loader import ResultSummary
from xpcsjax.gui.views.inspector import InspectorDock


def _cells(qtbot, diagnostics):
    summary = ResultSummary(
        result_dir=Path("."),
        success=True,
        convergence_status="converged",
        chi_squared=1.0,
        reduced_chi_squared=0.9,
        quality_flag="good",
        parameters={"D0_ref": 1234.5, "f0": 0.5, "f2": 1.5},
        uncertainties={"D0_ref": 12.0, "f0": 0.02, "f2": None},
        diagnostics=diagnostics,
    )
    dock = InspectorDock()
    qtbot.addWidget(dock)
    dock.show_summary(summary)
    table = dock._param_table
    return {
        table.item(row, 0).text(): (table.item(row, 2).text(), table.item(row, 2).toolTip())
        for row in range(table.rowCount())
    }


def test_inspector_marks_the_listed_parameters(qtbot):
    cells = _cells(qtbot, {"covariance_unidentified_parameters": ["f0", "f2"]})

    assert cells["f0"][0] == "0.02 (not identifiable)"
    assert "combination" in cells["f0"][1]
    # No number to qualify: the placeholder stays as it is.
    assert cells["f2"] == ("—", "")
    assert cells["D0_ref"] == ("12", "")


@pytest.mark.parametrize("listed", [None, "f0", 3, [], {"f0": 1}])
def test_inspector_ignores_a_missing_or_malformed_list(qtbot, listed):
    cells = _cells(qtbot, {"covariance_unidentified_parameters": listed})

    assert cells["f0"] == ("0.02", "")
