# Panchromium

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24736260.svg)](https://doi.org/10.5281/zenodo.24736260)

A crystal structure viewer in Python to create publication-quality figures in Blender.

In 1801 Andrés Manuel del Río found a new element in a Mexican
lead ore and called it *panchromium*, "all colours", for its many-coloured
salts. The element got rediscovered 30 years after and got called vanadium.

## Features

- CIF import with space-group symmetry expansion (gemmi), partial occupancies and displacement parameters
- Building the picture: unit cell, any range of cells (optionally closed on all faces), the asymmetric
  unit, growing along bonds and completing fragments; a **Whole molecules** switch keeps molecules and
  clusters from being cut at the cell walls
- Per-element colour, radius, material and visibility, and a look of its own for any selected atom
- Bonds: a table of element pairs (on/off, distance range, width, colour, two-tone) with a chart of the
  distances found in the crystal; Auto-connect, Connect Atoms for chosen atoms, and bonds finished at the edge
- Atom models: ball and stick, displacement ellipsoids (from the CIF's U values, at any probability, with
  principal ellipses), wireframe, and space filling
- Coordination polyhedra built from rules (centre atom, corner atoms, look), several per element, with a
  live preview: colour, opacity and material of the faces; edges as lines or tubes (solid, dashed or
  dotted, far edges dashed or hidden); centre atom, centre–corner bonds and corner atoms shown or hidden;
  nearly flat faces merged
- Styles: Shaded (lit, with optional ambient occlusion, lighting presets or your own lights), Plain-shaded
  (flat, outlined 2D look) and Pencil-hatched (colour-pencil sketch); materials such as glass and metals;
  backgrounds, depth fog, unit cell as lines, dashes, cylinders or bars; crystal axes and an element legend.
  Save your own styles (`.pstyle`)
- View along a, b or c, along any direction [uvw] or onto any plane (hkl), in orthographic or perspective view
- Picture files (`.pchr`) that keep the structure and every setting, and readable in a text editor
- Picture size in cm, inches or pixels (or fit the window): the view takes the picture's shape, so the PNG
  and the Blender render are framed exactly like the view, axes and legend included
- Export: PNG at any dpi, glTF, and a Blender script with shared meshes and editable materials
- Render in Blender from the app (Eevee or Cycles, in the background), with lights, a studio sweep and
  fog in Blender; the picture is shown when done
- Offline desktop app (PySide6 + PyVista), dark theme, drag and drop of CIF and `.pchr` files

## Install and run

**Windows, no Python needed:** download the installer or the portable zip from the Releases page.
See [INSTALL.md](INSTALL.md). To build those downloads yourself, see [packaging/README.md](packaging/README.md).

**From source (Windows, macOS, Linux):** Python 3.11 or newer (the tests pass on 3.11 and 3.13).

```
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python run.py path\to\structure.cif
```

On macOS and Linux use `python3 -m venv .venv`, `.venv/bin/pip` and `.venv/bin/python` instead.

In Blender, open the exported `.py` file in the Scripting tab and press Run
(tested with Blender 5.0). Run it in a new file: it replaces the contents of the
open scene. Press F12 to render with the settings from the Blender tab.

Or render without opening Blender: Render ▾ on the toolbar, Render with
Eevee or Render with Cycles. Blender is found in the usual install folders, on
`PATH`, or through the `PANCHROMIUM_BLENDER` environment variable; Choose Blender… on the
Blender tab points at another one. The tests render a tiny scene when Blender is installed (set
`PANCHROMIUM_NO_BLENDER=1` to skip them).

## Status

Version 0.1.1, the first public release (beta). Expect rough edges, and `.pchr` and `.pstyle` files may
change between 0.x versions (newer versions still open older files). The Windows downloads are tested on Windows 11. Running from source on macOS and Linux should work but has not
been tested yet. Please report problems and ideas on the Issues page.

Written in Python. Developed in VS Code with the help of an AI coding assistant.

## How to cite

If you use Panchromium in your work, please cite it as:

> Carrillo-Aravena, E. Panchromium (v0.1.1). DOI: [10.5281/zenodo.24736260](https://doi.org/10.5281/zenodo.24736260)

Write the version you used. The DOI always leads to the latest version on Zenodo, where each
version also has a DOI of its own. The "Cite this repository" button on GitHub gives the same
citation in APA and BibTeX.

## Licence

MIT, see `LICENSE` and `NOTICE`. If you use Panchromium, keep the copyright
notice, and please cite it as shown above.
