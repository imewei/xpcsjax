"""Qt is a required dependency, so a broken install must fail, not skip.

The other GUI test modules use ``pytest.importorskip("PySide6")``, which turns
an installed but unloadable Qt (for example missing libEGL) into skips.
"""


def test_qt_and_pyqtgraph_import() -> None:
    import pyqtgraph  # noqa: F401
    import PySide6.QtWidgets  # noqa: F401
