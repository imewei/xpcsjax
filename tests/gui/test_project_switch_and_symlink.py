"""A17/A18: opening a project retitles the sidebar; saving onto a symlink anchors to the link's dir."""

from PySide6.QtCore import Qt

from xpcsjax.gui.project.model import Project
from xpcsjax.gui.project.persist import load_project, save_project


def _window(qtbot):
    from xpcsjax.gui.views.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    return win


def _project_in(folder):
    folder.mkdir()
    cfg = folder / "fit.yaml"
    cfg.touch()
    project = Project()
    project.add_dataset(str(cfg))
    saved = folder / "work.xpcsproj"
    save_project(project, saved)
    return project, cfg, saved


def test_open_project_replaces_previous_sidebar_header(qtbot, tmp_path):
    _, _, saved = _project_in(tmp_path / "second")
    first = tmp_path / "first"
    win = _window(qtbot)
    win.create_project(first)
    win.open_project_from(saved)
    heading = win._sidebar._model.headerData(0, Qt.Orientation.Horizontal)
    assert heading == "second" and win._project_dir.name == "second"


def test_save_onto_symlink_encodes_paths_relative_to_the_link_directory(tmp_path):
    project, cfg, saved = _project_in(tmp_path / "second")
    link_dir = tmp_path / "first"
    link_dir.mkdir()
    link = link_dir / "linked.xpcsproj"
    link.symlink_to(saved)
    save_project(project, link)
    assert load_project(link).datasets[0].config_path == str(cfg)
