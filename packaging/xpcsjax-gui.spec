# ruff: noqa
# packaging/xpcsjax-gui.spec — build with: uv run pyinstaller packaging/xpcsjax-gui.spec
# Gotchas (see packaging/README.md):
#  - multiprocessing spawn: main() calls freeze_support(); the spec must bundle the
#    same interpreter so spawned workers re-exec correctly.
#  - JAX/jaxlib + PySide6 + pyqtgraph + datashader (numba) ship large data files;
#    collect them via collect_all / collect_data_files.
from PyInstaller.utils.hooks import collect_all  # noqa: E402

datas, binaries, hiddenimports = [], [], []
# The full xpcsjax runtime stack — compiled extensions + data files PyInstaller's
# static analysis misses (verified against pyproject dependencies):
for pkg in (
    "jax", "jaxlib", "xpcsjax", "PySide6", "pyqtgraph",
    "datashader", "xarray", "colorcet", "numba", "llvmlite", "nlsq", "evosax",
    "jaxopt", "h5py", "scipy",
    "matplotlib",  # worker-rendered publication figures ship mpl-data
    "numpy",        # direct runtime dep; pulled transitively by jax/scipy but
                    # listed explicitly so the drift guard requires no special-case
    "PIL",          # Pillow — dist name "pillow", import name "PIL"; matplotlib's
                    # image backend, ships a compiled _imaging extension plus
                    # dynamically loaded format plugins PyInstaller's static
                    # analysis misses
):  # xarray/colorcet are datashader's array backend + colormap data (ship data files);
    # they are direct `viz-fast` deps, so the drift-guard test below requires them here.
    d, b, h = collect_all(pkg)
    datas += d; binaries += b; hiddenimports += h

# Relative script paths resolve from THIS spec's directory (packaging/), not the cwd.
a = Analysis(["launch_gui.py"], datas=datas, binaries=binaries, hiddenimports=hiddenimports)
pyz = PYZ(a.pure)
# One-dir: the launcher excludes binaries (COLLECT gathers them), otherwise the stand-alone
# executable would be written to dist/xpcsjax-gui and collide with the dist/xpcsjax-gui/ folder.
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="xpcsjax-gui", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="xpcsjax-gui")
