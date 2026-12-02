# SPDX-License-Identifier: MIT
"""Copy the licence files of every library in the build venv into the app folder.

The Windows build ships other people's code (Python, Qt, VTK, numpy, ...), and their licences
ask us to pass their licence text along. build.ps1 runs this with the build venv's Python:

    python collect_licenses.py <app folder>

It makes <app folder>/third-party-licenses/<library>/ with each library's licence files,
plus Python's own licence.
"""
import shutil
import sys
from importlib import metadata
from pathlib import Path

LICENCE_WORDS = ("licen", "copying", "notice", "authors")   # matches LICENSE, LICENCE.txt, COPYING, NOTICE...
SKIP = {"pip", "setuptools", "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pefile",
        "pywin32-ctypes", "packaging", "wheel"}                # build tools, not shipped


def main(app_folder: Path):
    out = app_folder / "third-party-licenses"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    names = []
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name or name.lower() in SKIP:
            continue
        files = [f for f in (dist.files or [])
                 if ".dist-info" in str(f) and any(w in str(f).lower() for w in LICENCE_WORDS)]
        folder = out / name
        folder.mkdir(exist_ok=True)
        for f in files:
            src = Path(f.locate())
            if src.is_file():
                shutil.copy2(src, folder / f.name)
        summary = dist.metadata.get("License-Expression") or dist.metadata.get("License") or "see files"
        (folder / "ABOUT.txt").write_text(f"{name} {dist.version}\nLicence: {summary.splitlines()[0]}\n",
                                          encoding="utf-8")
        names.append(f"{name} {dist.version}")
    python_licence = Path(sys.base_prefix) / "LICENSE.txt"
    if python_licence.is_file():
        (out / "Python").mkdir(exist_ok=True)
        shutil.copy2(python_licence, out / "Python" / "LICENSE.txt")
        names.append(f"Python {sys.version.split()[0]}")
    (out / "README.txt").write_text(
        "Panchromium is built with these libraries. Each folder holds that library's licence.\n\n"
        + "\n".join(sorted(names, key=str.lower)) + "\n", encoding="utf-8")
    print(f"licences of {len(names)} libraries copied to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
