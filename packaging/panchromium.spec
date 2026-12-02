# PyInstaller recipe for the Windows build of Panchromium.
# Run it through build.ps1 (next to this file), not by hand: build.ps1 makes the clean
# build venv first, then copies the licences and makes the zip and the installer.
#
# It makes ONE FOLDER (dist/Panchromium) with Panchromium.exe and an _internal folder,
# not a single big .exe: a single .exe would unpack ~500 MB to a temp folder on every start.

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

HERE = Path(SPECPATH)            # the packaging folder
ROOT = HERE.parent               # the project folder (run.py, panchromium/)

# VTK is split into many small modules that are imported by name at run time,
# so PyInstaller can't see them all by reading the code. Take them all.
SKIP_VTK = ("vtkmodules.web", "vtkmodules.test")             # web server and VTK's own tests
SKIP_PYVISTA = ("pyvista.trame",)                            # browser viewer (needs trame, not installed)
hidden = (collect_submodules("vtkmodules", filter=lambda m: not m.startswith(SKIP_VTK))
          + collect_submodules("pyvista", filter=lambda m: not m.startswith(SKIP_PYVISTA))
          + ["pyvistaqt"])

datas = [(str(ROOT / "panchromium" / "assets"), "panchromium/assets")]   # the window icon
datas += [(str(ROOT / "pyproject.toml"), ".")]     # the version shown in Help ▸ About (read from here when frozen)
datas += collect_data_files("pyvista")
datas += collect_data_files("gemmi")

# Big Python libraries the app never uses; leaving them out keeps the download smaller.
excludes = ["tkinter", "pytest", "IPython", "jupyter", "notebook", "pandas",
            "PyQt5", "PyQt6", "PySide2",
            "vtkmodules.web", "vtkmodules.test", "pyvista.trame"]

a = Analysis(
    [str(ROOT / "run.py")],
    pathex=[str(ROOT)],
    datas=datas,
    hiddenimports=hidden,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Panchromium",
    icon=str(ROOT / "panchromium" / "assets" / "panchromium.ico"),
    # no black terminal window behind the app; build.ps1 -Console keeps one to read error messages
    console=os.environ.get("PANCHROMIUM_CONSOLE") == "1",
    version=str(HERE / "build" / "version_info.txt"),   # made by build.ps1 from pyproject.toml
    upx=False,
)

coll = COLLECT(exe, a.binaries, a.datas, name="Panchromium", upx=False)
