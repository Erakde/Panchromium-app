# Building the Windows downloads

This folder turns Panchromium into two files for people who don't have Python:

- `Panchromium-<version>-Setup.exe`: an installer (Start menu, uninstaller, optional .cif / .pchr link)
- `Panchromium-<version>-portable.zip`: unzip and double-click `Panchromium.exe`

Both contain the same app folder. It holds Python, Qt, VTK, numpy, scipy, gemmi and Panchromium itself.

## One-time setup

- Python 3.13 (`py -0` should list it)
- Inno Setup 6, to make the Setup.exe: `winget install JRSoftware.InnoSetup`

## Build

From the project folder:

```
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
```

This takes about 4 minutes, plus a few more the first time, when it makes `packaging\.build-venv`.
The results go to `packaging\dist\`. The version number comes from `pyproject.toml`.

Options:

| Option | What it does |
|---|---|
| `-Fresh` | delete the build venv and make it again (after changing `requirements-build.txt`, or to get newer libraries) |
| `-NoZip` / `-NoInstaller` | skip the zip / the Setup.exe |
| `-Console` | keep a terminal window behind the app that shows error messages (**for testing only**, never for a release) |

## The files

| File | What it is |
|---|---|
| `build.ps1` | runs everything, in order |
| `requirements-build.txt` | what goes into the build venv. Like `../requirements.txt` but with `PySide6-Essentials` (the app only uses QtCore/QtGui/QtWidgets, and this saves ~400 MB) |
| `panchromium.spec` | PyInstaller's recipe: start from `run.py`, take all of VTK, add the icon, leave out unused libraries. Makes **one folder**, not one big .exe, because a one-file .exe would unpack ~500 MB on every start |
| `collect_licenses.py` | copies every bundled library's licence into `third-party-licenses\` |
| `installer.iss` | Inno Setup's recipe for the Setup.exe. **Never change its `AppId`**, because Windows uses it to recognise updates |

## Before publishing a release

1. Change `version` in `pyproject.toml`.
2. Build, then test on a PC (or Windows Sandbox) **without Python**: install, open a CIF, render, uninstall.
3. On GitHub: **Releases → Draft a new release**, tag `v<version>`, and attach the Setup.exe and the zip.

If the app shows "Unhandled exception in script" or closes at once, build with `-Console` and
start `packaging\dist\Panchromium\Panchromium.exe` from a terminal to read the error. A missing module
usually means PyInstaller didn't see an import. Add it to `hidden` in `panchromium.spec`.
